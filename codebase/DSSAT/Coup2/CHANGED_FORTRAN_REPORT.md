# Coup2 — Modified DSSAT Fortran Source (HGS–DSSAT coupling)

These are copies of the Fortran routines changed in the cloned DSSAT source
(`Coup2/DSSAT`, branch `my_coup_branch`) relative to the original upstream
`origin/develop`. They are mirrored here (outside the read-only DSSAT clone)
so the changes can be version-controlled in this repository.

| # | File | Type | Description of change |
|---|------|------|-----------------------|
| 1 | `CSM_Main/CSM.for` | Modified | Added `DAS_str` character variable; at the end of the daily loop it builds a day-of-simulation filename string from `DAS` and prints it — a day-stamp hook used by the HGS coupling output. |
| 2 | `InputModule/COMSWI.blk` | Modified | Added new salinity simulation switch `ISWSAL` (`CHARACTER*1`) and inserted it into the `SWITCH` common block. |
| 3 | `Utilities/ModuleDefs.for` | Modified | Added `ISWSAL` (`CHARACTER*1`, salinity simulation switch Y/N) to the `SwitchType` derived type so the switch is available model-wide. |
| 4 | `SPAM/SPAM.for` | Modified | Declared `SALINITY` as `EXTERNAL`; added `ALPHA_SALT` (osmotic stress factor) and `EC_SW` (soil-solution EC) arrays and initialized them; after `ROOTWU`, calls the new `SALINITY` routine to reduce potential root water uptake for osmotic stress when `ISWSAL = 'Y'`. |
| 5 | `SPAM/SPSUBS.for` | Modified | Minor formatting only (trailing whitespace after `RETURN` in subroutine `XTRACT`); no functional change. |
| 6 | `Soil/SoilWater/RNOFF.for` | Modified | Surface runoff disabled — `RUNOFF` is forced to `0` (the SCS curve-number term is commented out) so all water infiltrates; overland flow / redistribution is handled by HGS. |
| 7 | `Soil/SoilWater/WATBAL.for` | Modified | Core coupling rewrite: reads `DAS` from `CONTROL`; disables native `INFIL`/`SATFLO` infiltration and `UP_FLOW`; instead calls `hgs_data` to import HGS drainage (`DRN`) and derive `SWDELTS`/`DRAIN`; adds a saturation-capping cascade that caps `SW+SWDELTS` at `SAT` and passes excess downward while preserving `DRN` for N transport; disables soil-evaporation subtraction from layer 1; reorders the soil-water flux integration; and writes per-day diagnostic files (`SWDELTS/X/U`, `DRN_RAW`, `SW`) via `write_to_file`. |
| 8 | `Soil/SoilWater/HGS_output.for` | New | New coupling I/O module. `write_to_file` appends one fixed-format line per day of per-layer arrays to `./data/<name>.txt` diagnostic files (with an optional `ET_TRACK` header); `hgs_data` reads HGS drainage `DRN` and computes `SWDELTS`/`DRAIN` for DSSAT. Bridges HGS soil-water fluxes into DSSAT `WATBAL`. |
| 9 | `Soil/SoilWater/SALINITY.for` | New | New routine computing osmotic-stress reduction of root water uptake (`ALPHA_SALT`, 0–1) from soil-solution EC per the HYDRUS-1D technical-manual approach (Šimůnek et al., 2013); outputs adjusted `TRWUP`/`RWU`. Called by `SPAM` (optionally `WATBAL`) when `ISWSAL = 'Y'`. |

> Note: `CMakeLists.txt` in the DSSAT clone is also modified (build-config change,
> not a Fortran routine) and is not included in this mirror.

---

## Daily checkpoint / restart package (HGS coupling)

To let the HGS controller stop each DSSAT node at the end of a simulated day and
restart it the next day continuing from exactly the saved state, a checkpoint /
restart system was added. A new module (`DSSAT_CheckpointMod`) provides the
save/read API, a new `CHECKPT` `DYNAMIC` step drives per-module state saves, and
the persistent state (module `SAVE` variables, output-file positions, cumulative
balance accumulators) of many subroutines is serialized to per-day binary files
under `data\ckpt` and reloaded on the next run. Because a restart process skips
`RUNINIT`/`SEASINIT`, most instrumented routines also add an append-reopen guard
so output files are reopened in append mode (instead of re-written with a new
header) and season-start reference values are restored from the checkpoint.

These checkpoint changes are **scattered across many subroutines** (not just the
9 coupling files above), which is why they were mirrored as a separate package.

| #  | File | Type | Description of checkpoint change |
|----|------|------|----------------------------------|
| 10 | `Utilities/DSSAT_Checkpoint.for` | New | Core module `DSSAT_CheckpointMod`. Provides the checkpoint API used everywhere else: `CKPT_EnsureDirs`, `CKPT_SaveMeta`/`CKPT_LoadMeta`, `CKPT_WriteReals`/`CKPT_ReadReals`/`CKPT_ReadRealsAt`, `CKPT_WriteWATBAL`/`CKPT_ReadWATBAL`, `CKPT_SavePlantState`/`CKPT_RestorePlantState`, `CKPT_SaveControlFile`, `CKPT_ReopenDaily`, `CKPT_CreateCouplingFlag`, and the `CKPT_IS_RESTART()` query. Reads/writes per-day binary state files under `data\ckpt`. |
| 11 | `CSM_Main/LAND.for` | Modified | `USE DSSAT_CheckpointMod`; adds a new `DYNAMIC .EQ. CHECKPT` branch that drives the save of all sub-module states at end of day, and replays initialization on restart. |
| 12 | `Plant/CERES-Wheat_Barley/CER_First_Trans_m.for` | Modified | Implements `CKPT_SavePlantState`/`CKPT_RestorePlantState` for the full CERES (CSCER) plant state (all persistent plant module variables). |
| 13 | `Plant/CERES-Wheat_Barley/CER_Output.for` | Modified | Adds a restart reopen guard (`CKPT_PLREOPEN`) using `CKPT_IS_RESTART()` so `PlantGro.OUT` is reopened in append mode on restart days instead of re-writing the header. |
| 14 | `Plant/CERES-Wheat_Barley/CSCER.for` | Modified | Adds a `CHECKPT` `DYNAMIC` branch that calls `CKPT_SavePlantState()` at end of day and restores plant state on restart. |
| 15 | `Soil/CENTURY_OrganicMatter/CENTURY.for` | Modified | Serializes the CENTURY organic-matter `SAVE` state to a per-day binary checkpoint file (`CKPT_FN`) and reloads it on restart. |
| 16 | `Soil/CERES_OrganicMatter/SoilOrg.for` | Modified | Serializes the CERES organic-matter persistent state to a checkpoint file and reloads it on restart. |
| 17 | `Soil/GHG/GHG_mod.for` | Modified | Adds a restart append-reopen guard (`CKPT_REOPENED`) so the GHG output file is reopened in append mode when `SEASINIT` is skipped on restart. |
| 18 | `Soil/Inorganic_K/SoilKi.for` | Modified | Serializes the inorganic-K persistent state to a checkpoint file and reloads it on restart. |
| 19 | `Soil/Inorganic_N/OPSOILNI.for` | Modified | Adds a restart append-reopen guard so `SoilNi.OUT` is reopened in append mode (its `SEASINIT` open is skipped on restart). |
| 20 | `Soil/Inorganic_N/SOILNI.for` | Modified | Adds a `CHECKPT` `DYNAMIC` branch saving the SoilNi persistent state for the HGS coupling; restores it on restart. |
| 21 | `Soil/Inorganic_N/SoilNiBal.for` | Modified | Persists season-start reference values and cumulative accumulators via `CKPT_WriteReals`/`CKPT_ReadReals`; adds a per-process append-reopen guard (`CKPT_ReopenDaily`) for the N-balance report file. |
| 22 | `Soil/Inorganic_P/SoilPi.for` | Modified | Serializes the inorganic-P persistent state to a checkpoint file and reloads it on restart. |
| 23 | `Soil/SOIL.for` | Modified | On restart, `SOILDYN`'s `SAVE` state (soil-profile arrays) is not checkpointed but rebuilt by replaying `RUNINIT` + `SEASINIT`, printing `[CKPT] SOILDYN SAVE state rebuilt on restart`. |
| 24 | `Soil/SoilUtilities/SoilNBalSum.for` | Modified | Persists the N-balance-summary initial reference values via `CKPT_WriteReals`/`CKPT_ReadRealsAt`, rebuilt on the final-day restart process where `SEASINIT` is skipped. |
| 25 | `Soil/SoilUtilities/SoilNoPoBal.for` | Modified | Persists organic-N/P balance reference values and accumulators via `CKPT_WriteReals`/`CKPT_ReadReals`; adds per-process append-reopen guards (`CKPT_ReopenDaily`) for the report files. |
| 26 | `Soil/SoilWater/OPSWBL.for` | Modified | Adds a restart append-reopen guard so `SoilWater.OUT` is reopened in append mode and `DOPRINT` restored (its `SEASINIT` setup is skipped on restart). |
| 27 | `Soil/SoilWater/OPWBAL.for` | Modified | Adds a restart append-reopen guard so `SoilWat.OUT` is reopened in append mode when `SEASINIT` is skipped on restart. |
| 28 | `Soil/SoilWater/WBAL.for` | Modified | Persists season-start water-balance reference values and cumulative accumulators via `CKPT_WriteReals`/`CKPT_ReadReals`; adds per-process append-reopen guards for the water-balance report files. |
| 29 | `SPAM/OpStemp.for` | Modified | Adds a restart append-reopen guard so `SoilTemp.OUT` is reopened in append mode (its `SEASINIT`, which opens the file and computes `N_LYR`, is skipped on restart). |
| 30 | `SPAM/ROOTWU.for` | Modified | Checkpoint/restart of root-water-uptake persistent counters that are normally set in `SEASINIT`; restored from the checkpoint on a restart process. |
| 31 | `SPAM/STEMP.for` | Modified | Adds a `CHECKPT` `DYNAMIC` branch saving the STEMP soil-temperature persistent state; restores it on restart. |
| 32 | `Utilities/OPSUM.for` | Modified | Restart guard for the `DATE_AND_TIME` wall-clock stamp normally set in `RUNINIT` (skipped on a coupling restart) so the summary time stamp remains valid. |
| 33 | `Utilities/UTILS.for` | Modified | Adds `USE DSSAT_CheckpointMod` to integrate the checkpoint utilities. |

> The `CHECKPT` `DYNAMIC` step and checkpoint hooks also touch some files already
> listed in the coupling table above (`CSM_Main/CSM.for`, `Utilities/ModuleDefs.for`,
> `Soil/SoilWater/WATBAL.for`, `SPAM/SPAM.for`, `SPAM/SPSUBS.for`); those copies are
> already mirrored and reflect both the coupling and the checkpoint changes.
