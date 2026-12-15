"""Build the three water-only coupled HGS-DSSAT models of the water-balance paper
as dated copies (run **once** before the model controllers).

    key      coupled model folder (under model/)      HGS prefix      DSSAT columns
    1area    Coupled_1D_1_area_{date}_raw             lys_e           9 nodes -> 1
    9areas   Coupled_1D_9_areas_{date}                lys_e_for_FSM   9 nodes -> 9
    fsm      Coupled_FSM_{date}                       FSM_e           132 nodes -> 132

Script version of model/Create_Coupled_Model_v1.ipynb (lysimeter) and
model/Create_Coupled_FSM_Model_v1.ipynb (field); the grok/DSSAT files are written by
pyHGSDSSAT.ModelPrep.Build_Coupled_Model_Files exactly as in those notebooks.

Two things are done after the standard build:

  * Soil hydraulic conductivity.  K of the soil materials in the coupled model's
    .mprops is set to the value of the standalone HGS models that were matched
    against standalone DSSAT (SOIL_K_SOURCES: gen_soil/gen_soil2 from lys_e.mprops,
    the five DSSAT soils dssat_soil1-5 from lys_e_5_l.mprops).  The template folders
    are not modified.
  * The lys_e template points its nodal fluid mass balance at the mapping folder of
    another model (absolute path).  In the day-groks the path is replaced with this
    model's own mapping folder (..\\mapping\\<name>), so the model is self-contained.

The 1area model is built as the pristine `_raw` folder that
Controller_Script_1d_v5.py copies into its run folder:
    python Controller_Script_1d_v5.py --model Coupled_1D_1_area_{date}
                                      --pristine Coupled_1D_1_area_{date}_raw
The other two are run with Controller_Script_for_FSM.py (--model / --prefix).

Usage:  python Create_Coupled_WB_Models.py [--date YYYYMMDD] [--only 1area 9areas fsm]
"""

import argparse
import contextlib
import datetime
import io
import os
import re
import sys

# Make the pyHGSDSSAT package importable regardless of where the script is run from
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import pyHGSDSSAT.ModelPrep as mp
import pyHGSDSSAT.CreateMapping as cm


# =====================================================================================
# CONFIG
# =====================================================================================
MOD_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', 'model'))
# Standalone DSSAT model copied into every DSSAT zone folder
DSSAT_MOD_DIR = os.path.join(MOD_DIR, r'DSSAT\Vanilla\wheat')
WHX_FILE = 'SWSW7501.WHX'
DSSAT_LAYERS = 9
# ET nodal-flux window [h]; must match GenerateNodalFluxTimeValueTableDSSATET (default 1)
ET_DURATION_H = 1

# Standalone HGS models matched against standalone DSSAT: source of the soil K values
# {mprops file: soil materials whose K isotropic is copied into the coupled model}
SOIL_K_SOURCES = {
    os.path.join(MOD_DIR, r'HGS\stand_alone\lys\hgs\lys_e.mprops'): ('gen_soil', 'gen_soil2'),
    os.path.join(MOD_DIR, r'HGS\stand_alone\lys\hgs\lys_e_5_l.mprops'):
        tuple('dssat_soil{}'.format(i) for i in range(1, 6)),
}

MODELS = {
    '1area': dict(
        folder='Coupled_1D_1_area_{date}_raw',
        hgs_mod_dir=os.path.join(MOD_DIR, r'HGS\stand_alone\lys_v2\HGS'),
        model_name='lys_e', mprops='lys_e.mprops', hgs_layers=12,
        # all nine control volumes drive one DSSAT column
        dssat_id_override=1,
        # sheet elevations in the mapping pickle (as in coupled_v5_raw)
        coupled_layer_name='Coup'),
    '9areas': dict(
        folder='Coupled_1D_9_areas_{date}',
        hgs_mod_dir=os.path.join(MOD_DIR, r'HGS\stand_alone\lys_v2\HGS'),
        model_name='lys_e_for_FSM', mprops='lys_e.mprops', hgs_layers=12,
        dssat_id_override=None, coupled_layer_name=None),
    'fsm': dict(
        folder='Coupled_FSM_{date}',
        hgs_mod_dir=os.path.join(MOD_DIR, r'HGS\stand_alone\FSM_v2\HGS'),
        model_name='FSM_e', mprops='FSM.mprops', hgs_layers=24,
        dssat_id_override=None, coupled_layer_name=None),
}


# =====================================================================================
# .mprops helpers
# =====================================================================================
def _material_k_line(lines, material):
    """Index of the value line of `K isotropic` inside the block of *material*."""
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == material)
    except StopIteration:
        return None
    for i in range(start + 1, len(lines)):
        s = lines[i].strip().lower()
        if s.startswith('end material'):
            break
        if s.startswith('k isotropic'):
            for j in range(i + 1, len(lines)):
                if lines[j].strip():
                    return j
    return None


def read_material_k(mprops_path, materials):
    """{material: K isotropic} for the materials present in the .mprops file."""
    with open(mprops_path, 'r') as fh:
        lines = fh.readlines()
    out = {}
    for mat in materials:
        j = _material_k_line(lines, mat)
        if j is not None:
            out[mat] = lines[j].split()[0]
    return out


def sync_soil_k(mprops_path, source_k):
    """Set K isotropic of the soil materials to the source values (as written there).
    Returns {material: (old, new)} for the materials found in the file."""
    with open(mprops_path, 'r') as fh:
        lines = fh.readlines()
    changes = {}
    for mat, k_new in source_k.items():
        j = _material_k_line(lines, mat)
        if j is None:
            continue
        k_old = lines[j].split()[0]
        indent = lines[j][:len(lines[j]) - len(lines[j].lstrip())]
        lines[j] = indent + k_new + '\n'
        changes[mat] = (k_old, k_new)
    with open(mprops_path, 'w') as fh:
        fh.writelines(lines)
    return changes


# =====================================================================================
# Build steps
# =====================================================================================
def localize_nfmb_paths(hgs_dir, mapping_dir, model_name):
    """Day-groks: absolute shapefile path of a `nodal fluid mass balance ... shp file`
    command -> ..\\mapping\\<name> of this model.  Returns the number of groks changed."""
    changed = 0
    for fname in os.listdir(hgs_dir):
        if not re.fullmatch(re.escape(model_name) + r'_day\d+\.grok', fname):
            continue
        path = os.path.join(hgs_dir, fname)
        with open(path, 'r') as fh:
            lines = fh.readlines()
        hit = False
        for i in range(len(lines) - 1):
            cmd = lines[i].strip().lower()
            target = lines[i + 1].strip()
            if cmd.startswith('nodal fluid mass balance') and cmd.endswith('shp file') \
                    and os.path.isabs(target):
                name = os.path.basename(target)
                if not os.path.isfile(os.path.join(mapping_dir, name + '.shp')):
                    raise FileNotFoundError(
                        '{}: {} is not in {}'.format(fname, name + '.shp', mapping_dir))
                lines[i + 1] = '..' + os.sep + os.path.basename(mapping_dir) + os.sep + name + '\n'
                hit = True
        if hit:
            with open(path, 'w') as fh:
                fh.writelines(lines)
            changed += 1
    return changed


def build_model(key, date):
    cfg = MODELS[key]
    name = cfg['folder'].format(date=date)
    hgs_mod_dir, model_name = cfg['hgs_mod_dir'], cfg['model_name']
    grok_path = os.path.join(hgs_mod_dir, model_name + '.grok')
    for label, path in [('HGS template dir', hgs_mod_dir), ('template grok', grok_path),
                        ('Acc_Files.txt', os.path.join(hgs_mod_dir, 'Acc_Files.txt')),
                        ('DSSAT FileX', os.path.join(DSSAT_MOD_DIR, WHX_FILE))] + \
            [('soil K source', p) for p in SOIL_K_SOURCES]:
        if not os.path.exists(path):
            raise FileNotFoundError('MISSING {}: {}'.format(label, path))
    if os.path.exists(os.path.join(MOD_DIR, name)):
        raise SystemExit('{} already exists - nothing was changed.'.format(
            os.path.join(MOD_DIR, name)))

    print('\n===== {} -> {} ====='.format(key, name))
    print('  HGS template :', grok_path)
    print('  DSSAT source :', DSSAT_MOD_DIR)
    # The package functions print one line per copied file; keep the log readable.
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):
        mod_dir, hgs_dir, dssat_dir, mapping_dir = mp.Create_Coupled_Model_Dir(MOD_DIR, name)
        _, cv_shp = cm.GenerateMappingShapefiles(hgs_mod_dir, mapping_dir, model_name)
        if cfg['dssat_id_override'] is not None:
            import geopandas as gpd
            gdf = gpd.read_file(cv_shp)
            gdf['dssat_id'] = str(cfg['dssat_id_override'])
            gdf.to_file(cv_shp)
        dlhl, hldl, hnsdb, dlhnsud = cm.DevelopVerticalMapping(DSSAT_LAYERS, cfg['hgs_layers'])
        hncvdm, dm_area_shp = cm.DevelopHorizontalMapping(cv_shp, mapping_dir)
        if cfg['coupled_layer_name']:
            cm.GenerateMappingPickle(mapping_dir, dlhl, hldl, hnsdb, dlhnsud, hncvdm,
                                     dm_area_shp, grok_file_path=grok_path,
                                     coupled_layer_name=cfg['coupled_layer_name'])
        else:
            cm.GenerateMappingPickle(mapping_dir, dlhl, hldl, hnsdb, dlhnsud, hncvdm,
                                     dm_area_shp)
        mp.Build_Coupled_Model_Files(MOD_DIR, model_name, name, hgs_mod_dir, DSSAT_MOD_DIR,
                                     hnsdb, dm_area_shp, et_duration_h=ET_DURATION_H)

    n_groks = len([f for f in os.listdir(hgs_dir)
                   if re.fullmatch(re.escape(model_name) + r'_day\d+\.grok', f)])
    print('  HGS nodes    : {}  ->  DSSAT columns: {}'.format(len(hncvdm), len(dm_area_shp)))
    print('  day-groks    : {} (day 0 to {})'.format(n_groks, n_groks - 1))

    source_k = {}
    for src, materials in SOIL_K_SOURCES.items():
        found = read_material_k(src, materials)
        missing = set(materials) - set(found)
        if missing:
            raise SystemExit('soil materials {} not in {}'.format(sorted(missing), src))
        source_k.update(found)
    changes = sync_soil_k(os.path.join(hgs_dir, cfg['mprops']), source_k)
    if not changes:
        raise SystemExit('no soil material {} in {}'.format(sorted(source_k), cfg['mprops']))
    for mat, (k_old, k_new) in changes.items():
        print('  K {:<10}: {} -> {}{}'.format(
            mat, k_old, k_new, '' if float(k_old) != float(k_new) else '  (unchanged)'))

    n_local = localize_nfmb_paths(hgs_dir, mapping_dir, model_name)
    if n_local:
        print('  nodal fluid mass balance shapefile path localised in {} day-groks'.format(n_local))

    with open(os.path.join(mod_dir, 'build_info.txt'), 'w') as fh:
        fh.write('Built {} by Create_Coupled_WB_Models.py\n'.format(
            datetime.datetime.now().strftime('%Y-%m-%d %H:%M')))
        fh.write('HGS template : {}\n'.format(grok_path))
        fh.write('DSSAT source : {}\n'.format(DSSAT_MOD_DIR))
        for src in SOIL_K_SOURCES:
            fh.write('Soil K source: {}\n'.format(src))
        for mat, (k_old, k_new) in changes.items():
            fh.write('  {} K isotropic: template {} -> model {}\n'.format(mat, k_old, k_new))
        fh.write('ET nodal-flux window: {} h\n'.format(ET_DURATION_H))
    print('  built        :', mod_dir)
    return mod_dir


def main():
    ap = argparse.ArgumentParser(description='Build the water-balance coupled models')
    ap.add_argument('--date', default=datetime.date.today().strftime('%Y%m%d'),
                    help='suffix of the model folders (default: today, YYYYMMDD)')
    ap.add_argument('--only', nargs='+', choices=list(MODELS), default=list(MODELS),
                    help='models to build (default: all)')
    args = ap.parse_args()
    for key in args.only:
        build_model(key, args.date)


if __name__ == '__main__':
    main()
