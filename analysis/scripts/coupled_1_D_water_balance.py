#!/usr/bin/env python3
"""
coupled_1_D_water_balance.py
─────────────────────────────────────────────────────────────────────────────
Water-balance table ONLY for the 1-D HGS-DSSAT coupled run — no figures.

Writes  coupled_water_balance.csv  (same layout and same numbers as the table
of coupled_1_D_diagnostic.py) and reports the Initial Water Storage difference
between HGS and DSSAT for the coupled 0–1.5 m zone.

All parsing and the table itself are the existing functions of
coupled_1_D_diagnostic.py (imported, unchanged):
  HGS  initial/final storage : trapezoidal VWC integral over 0–1.5 m at the
                               first / last observation-well record
  DSSAT                      : SoilWatBal.OUT ("Soil H20 (start)" etc.)

Usage
-----
    python coupled_1_D_water_balance.py                      # coupled_v5 -> analysis/Coupled_1_D_1_area
    python coupled_1_D_water_balance.py --model NAME --out DIR [--max-initial-diff MM]

--out is a folder name under analysis/ (or an absolute path).  With
--max-initial-diff the script exits with code 1 when |HGS − DSSAT| of the
initial storage exceeds that many mm.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd                          # noqa: E402
import coupled_1_D_diagnostic as D           # noqa: E402

INITIAL = 'Initial Water Storage'


def _previous_initial(csv_path: Path):
    """(DSSAT, HGS, diff) of the Initial Water Storage row of an existing table."""
    try:
        old = pd.read_csv(csv_path, index_col=0, encoding='utf-8')
        row = old.loc[INITIAL]
        return float(row.iloc[0]), float(row.iloc[1]), float(row.iloc[2])
    except (OSError, KeyError, ValueError, IndexError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--model', default='coupled_v5', help='model folder under model/')
    ap.add_argument('--zone', default='1', help='DSSAT zone folder (default 1)')
    ap.add_argument('--out', default='Coupled_1_D_1_area',
                    help='output folder under analysis/ or an absolute path')
    ap.add_argument('--max-initial-diff', type=float, default=None,
                    help='fail (exit 1) if |initial storage HGS - DSSAT| exceeds this [mm]')
    args = ap.parse_args(argv)

    # the table and console output contain a minus sign / dash outside cp1252
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

    model_dir = D.REPO_ROOT / 'model' / args.model
    hgs_dir = model_dir / 'hgs'
    dssat_dir = model_dir / 'dssat' / args.zone
    out_dir = Path(args.out) if Path(args.out).is_absolute() else D.REPO_ROOT / 'analysis' / args.out
    csv_path = out_dir / 'coupled_water_balance.csv'

    for needed in (dssat_dir / 'SoilWatBal.OUT', dssat_dir / 'ET.OUT'):
        if not needed.exists():
            print(f'  [ERROR] {needed} not found - the DSSAT season did not finish.')
            return 2

    hgs_times, hgs_vwc, hgs_z = D.parse_coupled_hgs_obs_well(hgs_dir, D.N_DAYS)
    if len(hgs_times) == 0:
        print(f'  [ERROR] no {D.MODEL_NAME}_day*o.observation_well_flow.1.dat files in {hgs_dir}')
        return 2
    df_wb = D.parse_coupled_hgs_water_balance(hgs_dir, D.N_DAYS)
    dssat_bal = D.parse_dssat_soilwatbal(dssat_dir / 'SoilWatBal.OUT')
    etaa_last = D.parse_dssat_et_last_etaa(dssat_dir / 'ET.OUT')

    hgs_init = D.hgs_storage_mm(hgs_vwc, hgs_z, 0)
    hgs_final = D.hgs_storage_mm(hgs_vwc, hgs_z, -1)
    hgs_et = D.hgs_total_et_mm(df_wb, D.HGS_AREA_M2, final_day_et_mm=etaa_last)

    previous = _previous_initial(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'  Model      : {model_dir}')
    print(f'  HGS record : {len(hgs_times):,} observation-well records, '
          f't = {hgs_times.min():.6f} - {hgs_times.max():.3f} d')
    D.task_water_balance_table(hgs_init, hgs_final, hgs_et, dssat_bal,
                               final_day_et_mm=etaa_last, out_path=str(csv_path))

    dssat_init = dssat_bal.get('initial_storage_mm', float('nan'))
    diff = hgs_init - dssat_init
    print('  Initial Water Storage, coupled zone 0-1.5 m')
    print(f'    HGS   : {hgs_init:10.4f} mm')
    print(f'    DSSAT : {dssat_init:10.4f} mm   (SoilWatBal.OUT, printed with 2 decimals)')
    print(f'    Diff  : {diff:+10.4f} mm   (HGS - DSSAT)')
    if previous is not None:
        print(f'    previous table in {out_dir.name}: DSSAT {previous[0]:.2f}, '
              f'HGS {previous[1]:.2f}, diff {previous[2]:+.2f} mm')
    if args.max_initial_diff is not None:
        ok = abs(diff) <= args.max_initial_diff
        print(f'    check |diff| <= {args.max_initial_diff:g} mm : {"PASS" if ok else "FAIL"}')
        return 0 if ok else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
