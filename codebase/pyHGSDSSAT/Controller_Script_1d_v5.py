"""Controller for the 1-D 1-area HGS-DSSAT run (Coupled_1D_1_area_<date>, built by
Create_Coupled_WB_Models.py) with synchronised initial soil water.

Same coupling as the earlier coupled_v5 runs (one DSSAT column for the whole
2 m x 2 m lysimeter, continuous DSSAT process of the `Coup` binary, daily file
handshake), with two differences:

  * Initial condition.  Right after the HGS day-0 run the DSSAT initial soil
    water (SH2O in *INITIAL CONDITIONS of the .WHX) is overwritten with the HGS
    layer-mean VWC of the coupled 0-1.5 m zone
    (ie.SyncDSSATInitialSoilWaterToHGS, match_storage=True), so HGS and DSSAT
    start from the same profile and the same water storage.  DSSAT is launched
    only after that.
  * Daily drainage fluxes come from ie.GenerateDSSATDailyDRNHGSVWCDiff ONLY
    (DRN_{day}.inp from the global fluid_mass_balance.1.dat).  No nodal-flux
    DRN routine is called.

No figures, plots or check files are produced.  After the season the water
balance table (coupled_water_balance.csv, no figures) is written by
analysis/scripts/coupled_1_D_water_balance.py.

DSSAT binary
------------
`Coup` reads ./data/DRN_{DAS-1}.inp - the file written by VWCDiff.  (`Coup2`
reads DRN_nodal_{DAS-1}.inp, which VWCDiff does not write.)  `Coup` runs as ONE
process for the whole season:
    day d:  HGS day d  ->  DRN_d.inp  ->  DSSAT simulates DAS d+1, writes
            {d+1}.txt and the SWDELT*mm rows  ->  ET sink for HGS day d+1
The process ends by itself at crop maturity (HARVS = M).

Model reset
-----------
Every run starts from the pristine model PRISTINE_MODEL_NAME (never modified).
The existing run folder is kept: it is renamed to
{COUPLED_MODEL_NAME}_run_{timestamp} unless ARCHIVE_PREVIOUS_RUN is False.

Usage:  python Controller_Script_1d_v5.py
        (optional overrides: --model NAME --pristine NAME --max-day N
                             --wb-out DIR|none --no-archive)
"""

import argparse
import datetime
import os
import re
import shutil
import subprocess
import sys
import time
import numpy as np

# Make the pyHGSDSSAT package importable regardless of where the script is run from
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import pyHGSDSSAT.ModelInfoExchange as ie

# Get Root Dir (script lives in codebase\pyHGSDSSAT)
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
MODEL_DIR = os.path.join(ROOT, 'model')

# ── Configuration ───────────────────────────────────────────────────────────
COUPLED_MODEL_NAME = 'Coupled_1D_1_area_20261123'
# Pristine (never-run) copy of the model the run folder is rebuilt from
# (built by Create_Coupled_WB_Models.py --date 20261123).
PRISTINE_MODEL_NAME = 'Coupled_1D_1_area_20261123_raw'
# HGS model prefix - daily files are lys_e_day{d}.grok
MODEL_NAME = 'lys_e'
# DSSAT executable: Coup (reads DRN_{day}.inp written by VWCDiff)
DSSAT_EXE_PATH = os.path.join(ROOT, r'codebase\DSSAT\Coup\DSSAT\build\bin\Debug\dscsm048.exe')
# DSSAT experiment FileX + treatment (1 = rain-fed, 0 kg N/ha)
WHX_FILE = 'SWSW7501.WHX'
DSSAT_TREATMENT = 1
# Keep the previous run folder (renamed) instead of deleting it.
ARCHIVE_PREVIOUS_RUN = True
# Limit the number of coupled days (None = all day-groks).  A shortened run
# stops DSSAT before maturity, so no season summary / water balance is written.
MAX_DAY_OVERRIDE = None
# Folder under analysis/ for coupled_water_balance.csv (None = skip the table).
WATER_BALANCE_OUT = 'Coupled_1_D_1_area_20261123'
# Seconds to wait for DSSAT to deliver one day / to finish the season.
DSSAT_DAY_TIMEOUT_S = 600
DSSAT_END_TIMEOUT_S = 180

WATER_BALANCE_SCRIPT = os.path.join(ROOT, 'analysis', 'scripts', 'coupled_1_D_water_balance.py')

# phgs prints a per-timestep progress table to stdout. Each data row starts
# with the '%done' column; the 4th numeric column is the current solution time.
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


def _tail(path, n=12):
    """Last n lines of a text file (empty string if it cannot be read)."""
    try:
        with open(path, 'r', errors='replace') as fh:
            return ''.join(fh.readlines()[-n:])
    except OSError:
        return ''


def _has_run_outputs(model_dir):
    """True if the folder holds results of a coupled run (HGS day outputs or
    DSSAT handshake / exchange files)."""
    hgs_dir = os.path.join(model_dir, 'hgs')
    if os.path.isdir(hgs_dir) and any(re.search(r'_day\d+o\.', f) for f in os.listdir(hgs_dir)):
        return True
    dssat_dir = os.path.join(model_dir, 'dssat')
    if os.path.isdir(dssat_dir):
        for zone in os.listdir(dssat_dir):
            zdir = os.path.join(dssat_dir, zone)
            if not os.path.isdir(zdir):
                continue
            if any(re.fullmatch(r'\d+\.txt', f) for f in os.listdir(zdir)):
                return True
            data = os.path.join(zdir, 'data')
            if os.path.isdir(data) and any(f.endswith(('.txt', '.inp')) for f in os.listdir(data)):
                return True
    return False


def reset_model(model_dir, pristine_dir, archive):
    """Rebuild model_dir from the pristine model; the previous run is renamed
    (archive=True) or deleted.  Fails before touching anything if the pristine
    model is missing, incomplete or not pristine."""
    name = os.path.basename(model_dir)
    print(f'[{name}] model   : {model_dir}')
    print(f'[{name}] pristine: {pristine_dir}')
    if os.path.normcase(os.path.abspath(model_dir)) == os.path.normcase(os.path.abspath(pristine_dir)):
        raise SystemExit('model and pristine folder are the same - nothing was changed.')
    for req in ('hgs', 'dssat', 'mapping', os.path.join('mapping', 'mapping_pkl.p')):
        if not os.path.exists(os.path.join(pristine_dir, req)):
            raise SystemExit(f'pristine model {pristine_dir} is missing {req} - nothing was changed.')
    if _has_run_outputs(pristine_dir):
        raise SystemExit(f'pristine model {pristine_dir} contains run outputs - it must be a '
                         f'never-run copy. Nothing was changed.')
    if os.path.isdir(model_dir):
        if archive and _has_run_outputs(model_dir):
            newest = max(e.stat().st_mtime for e in os.scandir(os.path.join(model_dir, 'hgs')))
            stamp = datetime.datetime.fromtimestamp(newest).strftime('%Y%m%d_%H%M')
            target = os.path.join(os.path.dirname(model_dir), f'{name}_run_{stamp}')
            n = 2
            while os.path.exists(target):
                target = os.path.join(os.path.dirname(model_dir), f'{name}_run_{stamp}_{n}')
                n += 1
            try:
                os.rename(model_dir, target)
            except OSError:
                # a file of the old run is open elsewhere: copy, then remove
                shutil.copytree(model_dir, target)
                shutil.rmtree(model_dir)
            print(f'[{name}] previous run kept as: {target}')
        else:
            shutil.rmtree(model_dir)
            print(f'[{name}] previous model folder removed')
    shutil.copytree(pristine_dir, model_dir)
    print(f'[{name}] model rebuilt from the pristine copy')


def _has_day_row(path, day, min_values):
    """True if the DSSAT exchange file has a complete row for *day*."""
    try:
        with open(path, 'r') as fh:
            for line in fh:
                toks = line.split()
                if len(toks) > min_values and toks[0] == str(day):
                    return True
    except OSError:
        pass
    return False


class CoupledRun:
    """One coupled coupled_v5 season (HGS day loop + one continuous DSSAT process per zone)."""

    def __init__(self, model_name, max_day_override):
        self.name = model_name
        self.model_dir = os.path.join(MODEL_DIR, model_name)
        self.hgs_dir = os.path.join(self.model_dir, 'hgs')
        self.dssat_dir = os.path.join(self.model_dir, 'dssat')
        self.batch_path = os.path.join(self.hgs_dir, 'batch.pfx')
        self.hgs_log = os.path.join(self.hgs_dir, 'hgs_run.log')
        self.day_string = MODEL_NAME + '_day'
        groks = [f for f in os.listdir(self.hgs_dir)
                 if re.fullmatch(re.escape(self.day_string) + r'\d+\.grok', f)]
        if not groks:
            raise SystemExit(f'no {self.day_string}*.grok files in {self.hgs_dir}')
        self.max_day = int(np.max([int(f[len(self.day_string):-5]) for f in groks]))
        self.shortened = False
        if max_day_override is not None and int(max_day_override) < self.max_day:
            self.max_day = int(max_day_override)
            self.shortened = True
            print(f'[{self.name}] MAX_DAY limited to {self.max_day} - DSSAT will be stopped '
                  f'before maturity (no season summary, no water balance table)')
        self.mapping = ie.ExposeMappingVariables(self.model_dir)
        self.zones = sorted({str(self.mapping['hncvdm'][n][0])
                             for n in ie.CoupledNodes(self.mapping)}, key=int)
        self.n_layers = len(self.mapping['dlhl'])
        self.procs = {}          # zone -> (Popen, log file handle, log path)
        self.sync_report = {}
        self.last_hgs_day = -1

    # ── HGS ────────────────────────────────────────────────────────────────
    def _run_hgs_exe(self, exe, show_progress=False):
        """Run grok/phgs with console output sent to hgs_run.log; phgs shows a
        single updating progress line."""
        with open(self.hgs_log, 'a') as log:
            if not show_progress:
                subprocess.run(['cmd', '/c', exe], cwd=self.hgs_dir,
                               stdout=log, stderr=subprocess.STDOUT)
                return
            wall_start = time.time()
            proc = subprocess.Popen(['cmd', '/c', exe], cwd=self.hgs_dir,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            last_pct, shown, last_sol = -10.0, False, None
            for line in proc.stdout:
                log.write(line)
                m = _HGS_PCT_RE.match(line)
                if m:
                    pct = min(float(m.group(1)), 100.0)
                    last_sol = m.group(2)
                    if pct - last_pct >= 1.0 or pct >= 100.0:
                        last_pct, shown = pct, True
                        print(f'\r    HGS progress: {pct:5.1f}%  '
                              f'solution time: {last_sol}', end='', flush=True)
            proc.wait()
            if shown:
                sol = last_sol if last_sol is not None else '?'
                print(f'\r    HGS progress: 100.0%  solution time: {sol}  '
                      f'(wall time: {_format_elapsed(time.time() - wall_start)})')

    def run_hgs_day(self, day):
        with open(self.batch_path, 'w') as f:
            f.write(self.day_string + str(day) + '\n')
        start = time.time()
        self._run_hgs_exe('grok')
        self._run_hgs_exe('phgs', show_progress=True)
        fmb = os.path.join(self.hgs_dir,
                           f'{MODEL_NAME}_day{day}o.fluid_mass_balance.1.dat')
        if not os.path.isfile(fmb) or os.path.getmtime(fmb) < start - 2:
            raise RuntimeError(f'HGS day {day} produced no {os.path.basename(fmb)} - '
                               f'see {self.hgs_log}\n{_tail(self.hgs_log)}')
        self.last_hgs_day = day

    # ── initial condition ──────────────────────────────────────────────────
    def sync_initial_soil_water(self):
        """SH2O of every DSSAT zone <- HGS layer-mean VWC (0-1.5 m), storage matched."""
        _, report = ie.SyncDSSATInitialSoilWaterToHGS(
            self.mapping, MODEL_NAME, self.hgs_dir, self.dssat_dir,
            whx_filename=WHX_FILE, match_storage=True, other_fields='as_read',
            return_report=True)
        if not report:
            raise RuntimeError(f'initial soil water was not synchronised - {WHX_FILE} or its '
                               f'*INITIAL CONDITIONS block was not found (see WARNING above)')
        self.sync_report = report
        for zone, r in report.items():
            depth = sum(r['dz_cm'])
            # DSSAT keeps the initial soil water with 3 decimals: the storage can be
            # matched to half of 0.001 x the thinnest layer.
            r['tol_mm'] = 0.5 * 0.001 * min(r['dz_cm']) * 10.0 + 1e-6
            print(f'[{self.name}] initial soil water synchronised, DSSAT zone {zone} '
                  f'(HGS state at t = {r["hgs_time_d"]:.3g} d, 0-{depth:g} cm):')
            print('    layer   thickness   HGS mean VWC   SH2O written')
            for k, (dz, v, s) in enumerate(zip(r['dz_cm'], r['hgs_layer_vwc'], r['sh2o']), 1):
                print(f'    {k:5d}   {dz:6.1f} cm   {v:12.6f}   {s:12.3f}')
            print(f'    storage HGS {r["hgs_storage_mm"]:.4f} mm | DSSAT {r["dssat_storage_mm"]:.4f} mm '
                  f'| difference {r["diff_mm"]:+.4f} mm  (profile-mean VWC '
                  f'{r["hgs_storage_mm"] / (depth * 10.0):.5f})')
            if abs(r['diff_mm']) > r['tol_mm']:
                raise RuntimeError(f'initial storage of zone {zone} differs by {r["diff_mm"]:+.4f} mm '
                                   f'(> {r["tol_mm"]:.3f} mm) after synchronisation')

    def check_dssat_initial_state(self):
        """Compare the soil water DSSAT actually starts with (first row of
        SW_beforeWB.txt = state at the start of DAS 1) with the HGS storage."""
        for zone, r in self.sync_report.items():
            path = os.path.join(self.dssat_dir, zone, 'data', 'SW_beforeWB.txt')
            with open(path, 'r') as fh:
                toks = fh.readline().split()
            sw = [float(t) for t in toks[1:1 + len(r['dz_cm'])]]
            dssat_mm = sum(s * dz * 10.0 for s, dz in zip(sw, r['dz_cm']))
            diff = r['hgs_storage_mm'] - dssat_mm
            print(f'[{self.name}] DSSAT zone {zone} starts with {dssat_mm:.4f} mm '
                  f'(HGS {r["hgs_storage_mm"]:.4f} mm, difference {diff:+.4f} mm)')
            if abs(diff) > r['tol_mm']:
                raise RuntimeError(f'DSSAT zone {zone} did not take the synchronised soil water: '
                                   f'SW at start = {sw}')

    # ── DSSAT ──────────────────────────────────────────────────────────────
    def launch_dssat(self):
        if not os.path.isfile(DSSAT_EXE_PATH):
            raise RuntimeError(f'DSSAT executable not found: {DSSAT_EXE_PATH}')
        for zone in self.zones:
            zdir = os.path.join(self.dssat_dir, zone)
            os.makedirs(os.path.join(zdir, 'data'), exist_ok=True)
            log_path = os.path.join(zdir, 'dssat_run.log')
            log = open(log_path, 'w')
            proc = subprocess.Popen([DSSAT_EXE_PATH, 'C', WHX_FILE, str(DSSAT_TREATMENT)],
                                    cwd=zdir, stdout=log, stderr=subprocess.STDOUT)
            self.procs[zone] = (proc, log, log_path)
            print(f'[{self.name}] DSSAT zone {zone} started (PID {proc.pid})')

    def _day_ready(self, zone, day):
        zdir = os.path.join(self.dssat_dir, zone)
        return (os.path.isfile(os.path.join(zdir, f'{day}.txt'))
                and _has_day_row(os.path.join(zdir, 'data', 'SWDELTXmm.txt'), day, self.n_layers)
                and _has_day_row(os.path.join(zdir, 'data', 'SWDELTUmm.txt'), day, self.n_layers))

    def wait_for_dssat_day(self, day):
        """Wait until every DSSAT zone has finished DAS *day* (handshake file
        {day}.txt and the ET rows of that day).  Returns False if DSSAT ended
        its season before simulating that day."""
        deadline = time.time() + DSSAT_DAY_TIMEOUT_S
        while True:
            if all(self._day_ready(z, day) for z in self.zones):
                return True
            ended = [z for z in self.zones
                     if self.procs[z][0].poll() is not None and not self._day_ready(z, day)]
            if ended:
                # outputs may have been flushed between the two checks
                time.sleep(0.5)
                if all(self._day_ready(z, day) for z in self.zones):
                    return True
                proc, _, log_path = self.procs[ended[0]]
                if os.path.isfile(os.path.join(self.dssat_dir, ended[0], 'SoilWatBal.OUT')) \
                        and proc.returncode == 0:
                    return False
                raise RuntimeError(f'DSSAT zone {ended[0]} stopped (exit code {proc.returncode}) '
                                   f'before DAS {day} - see {log_path}\n{_tail(log_path)}')
            if time.time() > deadline:
                log_path = self.procs[self.zones[0]][2]
                raise RuntimeError(f'DSSAT did not deliver DAS {day} within '
                                   f'{DSSAT_DAY_TIMEOUT_S} s - see {log_path}\n{_tail(log_path)}')
            time.sleep(0.1)

    def finish_dssat(self):
        """Let DSSAT run to the end of its season; returns True if every zone
        ended normally (season summary files written)."""
        complete = True
        for zone, (proc, log, log_path) in self.procs.items():
            try:
                proc.wait(timeout=0 if self.shortened else DSSAT_END_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
                complete = False
                if not self.shortened:
                    print(f'[{self.name}] WARNING: DSSAT zone {zone} was still waiting for HGS data '
                          f'after the last coupled day (maturity not reached) - stopped; '
                          f'season summary files are incomplete.')
            else:
                if proc.returncode != 0:
                    complete = False
                    print(f'[{self.name}] WARNING: DSSAT zone {zone} exit code {proc.returncode} '
                          f'- see {log_path}')
            log.close()
        self.procs = {}
        return complete

    def stop_dssat(self):
        """Terminate DSSAT processes left over after an error."""
        for zone, (proc, log, _) in self.procs.items():
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            log.close()
        self.procs = {}

    # ── coupled season ─────────────────────────────────────────────────────
    def run(self):
        start = time.time()
        try:
            print(f'===== Day 0/{self.max_day} =====')
            self.run_hgs_day(0)
            # HGS initial state -> DSSAT initial soil water, before DSSAT starts
            self.sync_initial_soil_water()
            # DRN_0.inp for DSSAT DAS 1 (VWC-diff route, global fluid mass balance)
            ie.GenerateDSSATDailyDRNHGSVWCDiff(self.mapping, 0, MODEL_NAME,
                                               self.hgs_dir, self.dssat_dir)
            self.launch_dssat()

            for day in range(1, self.max_day + 1):
                if not self.wait_for_dssat_day(day):
                    print(f'[{self.name}] DSSAT ended its season before DAS {day} (maturity) - '
                          f'coupled loop stops after HGS day {day - 1}')
                    break
                if day == 1:
                    self.check_dssat_initial_state()
                print(f'===== Day {day}/{self.max_day} =====')
                # DSSAT ET of this day -> HGS nodal sink ({day}nflux.txt)
                ie.GenerateNodalFluxTimeValueTableDSSATET(self.mapping, day,
                                                          self.hgs_dir, self.dssat_dir)
                self.run_hgs_day(day)
                # DRN_{day}.inp for the next DSSAT day (VWC-diff route)
                ie.GenerateDSSATDailyDRNHGSVWCDiff(self.mapping, day, MODEL_NAME,
                                                   self.hgs_dir, self.dssat_dir)
            complete = self.finish_dssat()
        except BaseException:
            self.stop_dssat()
            raise
        elapsed = time.time() - start
        print(f'===== Simulation complete: HGS days 0 to {self.last_hgs_day} in '
              f'{_format_elapsed(elapsed)} ({elapsed:.1f} s) =====')
        return complete


def write_water_balance(model_name, out, tol_mm):
    """coupled_water_balance.csv via the table-only analysis script (no figures)."""
    if not os.path.isfile(WATER_BALANCE_SCRIPT):
        print(f'water balance table skipped - {WATER_BALANCE_SCRIPT} not found')
        return
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    sys.stdout.flush()
    res = subprocess.run([sys.executable, WATER_BALANCE_SCRIPT, '--model', model_name,
                          '--out', out, '--max-initial-diff', f'{tol_mm:.6f}'], env=env)
    if res.returncode == 1:
        print('WARNING: Initial Water Storage difference in coupled_water_balance.csv '
              'is larger than expected.')
    elif res.returncode != 0:
        print('WARNING: the water balance table was not written.')


def main():
    ap = argparse.ArgumentParser(description='coupled_v5 controller (synchronised initial soil water)')
    ap.add_argument('--model', default=COUPLED_MODEL_NAME, help='run folder under model/')
    ap.add_argument('--pristine', default=PRISTINE_MODEL_NAME, help='pristine model under model/')
    ap.add_argument('--max-day', type=int, default=MAX_DAY_OVERRIDE, help='last coupled HGS day')
    ap.add_argument('--wb-out', default=WATER_BALANCE_OUT,
                    help="folder under analysis/ for coupled_water_balance.csv ('none' = skip)")
    ap.add_argument('--no-archive', action='store_true',
                    help='delete the previous run folder instead of renaming it')
    args = ap.parse_args()

    if not os.path.isfile(DSSAT_EXE_PATH):
        raise SystemExit(f'DSSAT executable not found: {DSSAT_EXE_PATH}')
    reset_model(os.path.join(MODEL_DIR, args.model), os.path.join(MODEL_DIR, args.pristine),
                archive=ARCHIVE_PREVIOUS_RUN and not args.no_archive)

    run = CoupledRun(args.model, args.max_day)
    complete = run.run()

    wb_out = None if args.wb_out is None or str(args.wb_out).lower() == 'none' else args.wb_out
    if wb_out is None:
        return
    if not complete:
        print('water balance table skipped - the DSSAT season summary is incomplete')
        return
    tol = max(r['tol_mm'] for r in run.sync_report.values())
    # SoilWatBal.OUT prints the DSSAT storage with 2 decimals
    write_water_balance(args.model, wb_out, tol + 0.005)


if __name__ == '__main__':
    main()
