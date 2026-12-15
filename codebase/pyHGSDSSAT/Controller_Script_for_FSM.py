import argparse
import subprocess
import os
import pathlib
import re
import shutil
import time
import numpy as np
import pyHGSDSSAT.ModelPrep as mp
import pyHGSDSSAT.CreateMapping as cm
import pyHGSDSSAT.ModelInfoExchange as ie

# Get Root Dir
ROOT = os.path.dirname(os.path.dirname(os.getcwd()))
MODEL_DIR = os.path.join(ROOT,'model')

# Optional command-line overrides; without arguments the script runs Coupled_FSM_20261123.
#   9-area lysimeter: --model Coupled_1D_9_areas_20261123 --prefix lys_e_for_FSM
_ap = argparse.ArgumentParser(description='Water-only coupled controller '
                              '(one DSSAT restart per zone and day)')
_ap.add_argument('--model', default='Coupled_FSM_20261123',  #Coupled_1D_9_areas_20261123, coupled_FSM, coupled_FSM_triangular
                 help='coupled model folder under model/')
_ap.add_argument('--prefix', default='FSM_e',  #lys_e_for_FSM FSM_e, lys_e_triangular_FSM
                 help='HGS model prefix of the day-groks')
_ap.add_argument('--ic-fields', choices=['as_written', 'as_read'], default='as_written',
                 help="initial SNH4/SNO3 of the .WHX when SH2O is synchronised to HGS: "
                      "'as_read' keeps the values standalone DSSAT reads from the file "
                      "(fixed columns), 'as_written' re-aligns the written values")
_ap.add_argument('--match-storage', action='store_true',
                 help='round the synchronised SH2O so the DSSAT profile storage equals HGS')
_args = _ap.parse_args()

# Get directories for model
COUPLED_MODEL_NAME = _args.model
COUPLED_MODEL_DIR = os.path.join(MODEL_DIR,COUPLED_MODEL_NAME)
MAPPING_DIR = os.path.join(COUPLED_MODEL_DIR,'mapping')
COUPLED_HGS_DIR = os.path.join(COUPLED_MODEL_DIR,'hgs')
COUPLED_DSSAT_DIR = os.path.join(COUPLED_MODEL_DIR,'dssat')
# Model Name
MODEL_NAME = _args.prefix
# Path to batch file
batch_path = os.path.join(COUPLED_HGS_DIR,'batch.pfx')

# Path to DSSAT Executable
DSSAT_EXE_PATH = os.path.join(ROOT,r'codebase\DSSAT\Coup2\DSSAT\build\bin\Debug\dscsm048.exe')

# All HGS (grok/phgs) console output is redirected here instead of the terminal.
# HGS prints its entire run progress to stdout; capturing it to a file keeps the
# terminal limited to the coupling progress (which DSSAT node runs + checkpoint
# status) while still preserving the full HGS log for debugging.
HGS_LOG = os.path.join(COUPLED_HGS_DIR, 'hgs_run.log')

# phgs prints a per-timestep progress table to stdout. Each data row starts
# with the '%done' column, which is the percent of the simulation completed
# (current solution time / final time). The 4th numeric column is the current
# solution time (the model/simulation time reached so far). Example row:
#    0.07 7.4580413563E-04 1.0000000000E-03 1.7458041356E-03 Accept timestep
#    %done  local dt        global dt        solution time
_HGS_PCT_RE = re.compile(
    r'^\s*([0-9]+\.[0-9]+)\s+[0-9.eE+\-]+\s+[0-9.eE+\-]+\s+([0-9.eE+\-]+)')


def _format_elapsed(seconds):
    """Format a wall-clock duration (seconds) as Hh Mm Ss for readable logs."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f'{h}h {m:02d}m {s:02d}s'
    if m:
        return f'{m}m {s:02d}s'
    return f'{s}s'


def _run_hgs(exe, show_progress=False):
    """Run an HGS executable (grok/phgs) with its console output sent to HGS_LOG.
    When show_progress is True, phgs stdout is streamed and parsed so a single
    updating line showing the '% done' and the current HGS solution time is
    shown in the terminal (the full log still goes to HGS_LOG)."""
    with open(HGS_LOG, 'a') as log:
        if not show_progress:
            subprocess.run(['cmd', '/c', exe], cwd=COUPLED_HGS_DIR,
                           stdout=log, stderr=subprocess.STDOUT)
            return
        wall_start = time.time()
        proc = subprocess.Popen(['cmd', '/c', exe], cwd=COUPLED_HGS_DIR,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        last_pct, shown, last_sol = -10.0, False, None
        for line in proc.stdout:
            log.write(line)
            m = _HGS_PCT_RE.match(line)
            if m:
                pct = min(float(m.group(1)), 100.0)
                last_sol = m.group(2)
                # Only refresh the line on meaningful jumps to avoid flicker.
                if pct - last_pct >= 1.0 or pct >= 100.0:
                    last_pct = pct
                    shown = True
                    print(f'\r    HGS progress: {pct:5.1f}%  '
                          f'solution time: {last_sol}', end='', flush=True)
        proc.wait()
        if shown:
            sol = last_sol if last_sol is not None else '?'
            elapsed = _format_elapsed(time.time() - wall_start)
            print(f'\r    HGS progress: 100.0%  solution time: {sol}  '
                  f'(wall time: {elapsed})')


def prepare_dssat_dir(dssat_dir, last_day=False):
    """Create required directories and flag file before launching DSSAT."""
    pathlib.Path(os.path.join(dssat_dir, 'data', 'ckpt')).mkdir(
        parents=True, exist_ok=True)
    flag = os.path.join(dssat_dir, 'data', 'HGS_COUPLING')
    # HGS_COUPLING must be a regular FILE. Fortran INQUIRE(FILE=...) does
    # not detect directories, so a stray directory with this name (copied
    # from the source DSSAT data folder) would disable coupling mode.
    if os.path.isdir(flag):
        shutil.rmtree(flag)
    if not os.path.isfile(flag):
        open(flag, 'w').close()
    # HGS_LASTDAY signals the final coupled day. When present, the DSSAT
    # restart process falls through to SEASEND/ENDRUN (instead of STOP 0)
    # and writes the season-summary files (SoilWatBal, SWBalSum,
    # Evaluate, OVERVIEW, Summary). It must be absent on all other days.
    last_flag = os.path.join(dssat_dir, 'data', 'HGS_LASTDAY')
    if os.path.isdir(last_flag):
        shutil.rmtree(last_flag)
    if last_day:
        if not os.path.isfile(last_flag):
            open(last_flag, 'w').close()
    elif os.path.isfile(last_flag):
        os.remove(last_flag)

def _zone_checkpoint_done(dssat_dir, since_ts):
    """True if this DSSAT zone wrote an end-of-day checkpoint after since_ts.
    Checkpoints are named '{DAS:04d}_*.bin' in data/ckpt; a fresh *_CTRL.bin
    means the restart advanced one full day and saved its end-of-day state."""
    ckpt_dir = os.path.join(dssat_dir, 'data', 'ckpt')
    if not os.path.isdir(ckpt_dir):
        return False
    for name in os.listdir(ckpt_dir):
        if name.endswith('_CTRL.bin'):
            try:
                if os.path.getmtime(os.path.join(ckpt_dir, name)) >= since_ts:
                    return True
            except OSError:
                pass
    return False


def run_dssat_for_all_zones(day, last_day=False):
    DSSAT_exe = r'C:\Users\glogow0000\HGS-DSSAT\codebase\DSSAT\Coup2\DSSAT\build\bin\Debug\dscsm048.exe'
    # Iterate over each DSSAT zone directory (coupled_FSM\dssat\{node}) in
    # ascending numeric node order so the progress log is readable.
    zone_dirs = [os.path.join(COUPLED_DSSAT_DIR, z) for z in os.listdir(COUPLED_DSSAT_DIR)
                 if os.path.isdir(os.path.join(COUPLED_DSSAT_DIR, z))]
    zone_dirs.sort(key=lambda p: int(os.path.basename(p)))
    # Reverse lookup so each DSSAT zone folder reports which HGS mesh node it
    # is coupled to. mapping['hncvdm'] maps HGS node -> [dssat_id, area]; the
    # DSSAT zone folders are named by dssat_id, so invert it (keys stringified
    # to match the folder basename).
    dssat_to_hgs = {str(v[0]): str(hgs_node)
                    for hgs_node, v in mapping['hncvdm'].items()}
    done, missing = 0, []
    for DSSAT_dir in zone_dirs:
        node_id = os.path.basename(DSSAT_dir)
        hgs_node = dssat_to_hgs.get(node_id, '?')
        prepare_dssat_dir(DSSAT_dir, last_day=last_day)
        start_ts = time.time()
        print(f'[Day {day}] running DSSAT node {node_id}. '
              f'Taking data from HGS node {hgs_node}.')
        # DSSAT's own stdout/stderr is suppressed; a non-zero exit still raises.
        subprocess.run([DSSAT_exe, 'C', 'SWSW7501.WHX', '1'], cwd=DSSAT_dir,
                       check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        # On the final day each DSSAT node runs through to SEASEND/ENDRUN and
        # writes its season-summary files instead of an end-of-day checkpoint,
        # so there is no checkpoint to verify (and none is needed).
        if last_day:
            continue
        if _zone_checkpoint_done(DSSAT_dir, start_ts):
            done += 1
        else:
            missing.append(node_id)
    total = len(zone_dirs)
    if last_day:
        print(f'[Day {day}] final day - DSSAT run complete for all {total} nodes '
              f'(season summaries written; no checkpoint needed)')
    elif missing:
        print(f'[Day {day}] checkpoint INCOMPLETE: {done}/{total} DSSAT nodes '
              f'(missing: {", ".join(missing)})')
    else:
        print(f'[Day {day}] checkpoint complete for all {total} DSSAT nodes')

# Backup model name
BACKUP_MODEL_NAME = COUPLED_MODEL_NAME + '_backup'
BACKUP_MODEL_DIR = os.path.join(MODEL_DIR,BACKUP_MODEL_NAME)
BACKUP_MAPPING_DIR = os.path.join(BACKUP_MODEL_DIR,'mapping')
BACKUP_HGS_DIR = os.path.join(BACKUP_MODEL_DIR,'hgs')
BACKUP_DSSAT_DIR = os.path.join(BACKUP_MODEL_DIR,'dssat')
# Check if backup exists
if os.path.isdir(BACKUP_MODEL_DIR):
    # Replace model directory with the backup to remove all output files
    shutil.rmtree(COUPLED_MODEL_DIR)  # remove entire destination
    shutil.copytree(BACKUP_MODEL_DIR, COUPLED_MODEL_DIR)
else:
    # Create model folder backup
    shutil.copytree(COUPLED_MODEL_DIR, BACKUP_MODEL_DIR)

# Get list of day grok files in directory
model_day_string = MODEL_NAME + '_day'
day0file = model_day_string + '{}.grok'.format(0)
grok_files = [file for file in os.listdir(COUPLED_HGS_DIR) if (model_day_string in file) & (not('o.' in file))]
# Get highest day number
days = [int(x.split(model_day_string)[1].split('.')[0]) for x in grok_files]
MAX_DAY = np.max(days)

# Expose Mapping
mapping = ie.ExposeMappingVariables(COUPLED_MODEL_DIR)

# Run HGS Day 0
# Start the wall-clock timer for the entire coupled simulation so the total
# run time can be reported once everything finishes.
SIM_START_TS = time.time()
# Write first batch file for day 0
with open(batch_path, 'w') as f:
    f.write(model_day_string + '0' + '\n')
# Call Grok and Phgs with subprocess (console output redirected to hgs_run.log)
_run_hgs('grok')
_run_hgs('phgs', show_progress=True)
# Align DSSAT initial soil water (SH2O in *INITIAL CONDITIONS of each node's
# .WHX) with the HGS day-0 starting VWC so both models begin identically.
# Must run after the HGS day-0 phgs run (produces the nodal FMB) and before
# the Day 0 DSSAT zones are launched.
ie.SyncDSSATInitialSoilWaterToHGS(mapping, MODEL_NAME, COUPLED_HGS_DIR, COUPLED_DSSAT_DIR,
                                  match_storage=_args.match_storage,
                                  other_fields=_args.ic_fields)
# Generate DRN values for this DSSAT day
ie.GenerateDSSATDailyDRNHGSNodalFlux2(mapping,0,MODEL_NAME,COUPLED_HGS_DIR,COUPLED_DSSAT_DIR)
ie.GenerateDSSATDailyDRNHGSVWCDiff(mapping,0,MODEL_NAME,COUPLED_HGS_DIR,COUPLED_DSSAT_DIR)
# Run all existing DSSAT models for HGS zones after day 0 HGS run
run_dssat_for_all_zones(0)

# Run Coupled Model for all remaining days
for i in range(1,MAX_DAY+1):
    # Update batch file for current day
    with open(batch_path, 'w') as f:
        f.write(model_day_string + '{}'.format(i) + '\n')
    print(f'===== Day {i}/{MAX_DAY} =====')
    # Generate DSSAT ET Fluxes for this HGS day
    ie.GenerateNodalFluxTimeValueTableDSSATET(mapping, i, COUPLED_HGS_DIR, COUPLED_DSSAT_DIR)
    # Run HGS (grok + phgs); console output goes to hgs_run.log, not the terminal
    _run_hgs('grok')
    _run_hgs('phgs', show_progress=True)
    # Generate DRN values for this DSSAT day
    ie.GenerateDSSATDailyDRNHGSNodalFlux2(mapping,i,MODEL_NAME,COUPLED_HGS_DIR,COUPLED_DSSAT_DIR)
    ie.GenerateDSSATDailyDRNHGSVWCDiff(mapping,i,MODEL_NAME,COUPLED_HGS_DIR,COUPLED_DSSAT_DIR)
    # Run DSSAT restart for each DSSAT zone after HGS day processing
    run_dssat_for_all_zones(i, last_day=(i == MAX_DAY))

# Report the total wall-clock time taken by the entire coupled simulation.
SIM_ELAPSED = time.time() - SIM_START_TS
print(f'===== Simulation complete: {MAX_DAY + 1} days '
      f'(day 0 to {MAX_DAY}) in {_format_elapsed(SIM_ELAPSED)} '
      f'({SIM_ELAPSED:.1f} s) =====')
