# HGS-DSSAT 1.0 (under development)

HGS-DSSAT couples **HydroGeoSphere (HGS)**, a surface–subsurface hydrological
simulator, with **DSSAT** crop models. HGS simulates water flow and supplies
drainage to DSSAT; DSSAT supplies evapotranspiration sinks to HGS. The coupling
advances the models day by day.

The framework is developed by **Dr. Arkadiusz Glogowski** and **Paul Southard**.
This public repository contains the water-coupling files and model inputs
described below. It does not contain the separate nitrogen-coupled model
configurations.

## Repository contents

| Path | Contents |
|------|----------|
| [`codebase/DSSAT/Coup2/`](codebase/DSSAT/Coup2/) | Copies of modified and new DSSAT Fortran files, including coupling and checkpoint/restart changes. |
| [`codebase/pyHGSDSSAT/`](codebase/pyHGSDSSAT/) | Water-model builder, 1-D and FSM controllers, and the `pyHGSDSSAT` Python modules. |
| [`model/HGS/stand_alone/`](model/HGS/stand_alone/) | Stand-alone lysimeter and field-model HGS inputs. |
| [`model/DSSAT/Vanilla/wheat/`](model/DSSAT/Vanilla/wheat/) | Stand-alone wheat experiment and measured-data files. |
| [`model/Coupled_1D_9_areas_20261123/`](model/Coupled_1D_9_areas_20261123/) | Coupled 1-D lysimeter inputs, nine DSSAT zones and mapping. |
| [`model/Coupled_FSM_20261123/`](model/Coupled_FSM_20261123/) | Coupled field-model inputs, DSSAT zones and mapping. |
| [`analysis/scripts/`](analysis/scripts/) | Stand-alone and coupled water diagnostics and visualization scripts. |

Model run outputs, diagnostic tables and figures are not included. HGS initial
head files required by the field-model inputs are included.

### Stand-alone HGS inputs

The lysimeter inputs in `lys/hgs` and `lys_v2/HGS` are retained separately:
their files differ. The standalone diagnostics currently use `lys/hgs`, while
the coupled-model builder uses `lys_v2/HGS` as a template and also reads soil
properties from `lys/hgs`. The builder uses `FSM_v2/HGS` for the field model.

### Modified DSSAT source

[`codebase/DSSAT/Coup2/`](codebase/DSSAT/Coup2/) contains the mirrored changed
files, **not a complete DSSAT source checkout or a compiled executable**. The
coupling changes include water exchange and daily checkpoint/restart support.
Some shared DSSAT files also contain crop and soil nitrogen or salinity code;
these files are not separate nitrogen-coupled model configurations.

See the [Fortran change report](codebase/DSSAT/Coup2/CHANGED_FORTRAN_REPORT.md)
and the [DSSAT license notice](codebase/DSSAT/Coup2/license.txt).
The modified `CMakeLists.txt` from the development DSSAT checkout is not
included in this mirror.

## Software and data requirements

* A licensed HydroGeoSphere installation with `grok` and `phgs`.
* A compatible DSSAT source checkout and a working build that incorporates
  the mirrored changes and the necessary build configuration. The complete
  source tree, build configuration and executable are not supplied here.
* Python 3 and the packages used by the scripts, including `numpy`, `pandas`,
  `matplotlib`, `scipy`, `geopandas` and `shapely`.
* DSSAT weather, soil, cultivar and other data referenced by the experiment,
  available through a separately configured DSSAT installation. The wheat
  folder here does not contain all DSSAT data files.

The current controllers are Windows-oriented. Some copied scripts still assume
the original `HGS-DSSAT` directory name or contain paths to the development
checkout. Controller executable paths, model and diagnostic paths, and mapping
paths must be checked and adapted to the local installation before use. In
particular, the 1-D controller defaults to a one-area model that is not included
as a prebuilt model here. The copied scripts and model inputs have not yet been
validated end to end in this public checkout.

## Water-model workflow

### Build models

[`Create_Coupled_WB_Models.py`](codebase/pyHGSDSSAT/Create_Coupled_WB_Models.py)
creates dated coupled model directories using `ModelPrep.py` and
`CreateMapping.py`. It supports `1area`, `9areas` and `fsm`; the prebuilt input
sets included here are the nine-area and FSM configurations dated 20261123.
The builder creates mapping files, DSSAT zone folders and daily HGS grok files.
Review its paths and prerequisites before running it:

```powershell
cd codebase\pyHGSDSSAT
python Create_Coupled_WB_Models.py --help
```

### Run models

[`Controller_Script_for_FSM.py`](codebase/pyHGSDSSAT/Controller_Script_for_FSM.py)
supports the field model and the nine-area lysimeter through its `--model` and
`--prefix` options. [`Controller_Script_1d_v5.py`](codebase/pyHGSDSSAT/Controller_Script_1d_v5.py)
is the controller for the one-area lysimeter, which must be built separately.
Review the controllers' executable paths and backup behavior before running:
the FSM controller can replace a model directory with its backup.

The coupled workflow runs HGS, transfers drainage to DSSAT, runs each DSSAT zone
using daily checkpoints, and transfers DSSAT ET back to HGS for the next day.

### Analyze results

Run the models first: the diagnostic scripts read simulation outputs and cannot
produce the figures from the input-only files included here. Review and adapt
their configured model names, prefixes and paths before use.

| Scripts | Purpose |
|---------|---------|
| [`stand_alone_diagnostic.py`](analysis/scripts/stand_alone_diagnostic.py), [`Stand_alone_visualze.py`](analysis/scripts/Stand_alone_visualze.py) | Stand-alone HGS and DSSAT water-balance and VWC comparisons. |
| [`diagnose_flux_loop_3d.py`](analysis/scripts/diagnose_flux_loop_3d.py), [`coupled_3_d_diagnostic.py`](analysis/scripts/coupled_3_d_diagnostic.py) | Coupled water exchange and model diagnostics. |
| [`1_d_FSM_vis.py`](analysis/scripts/1_d_FSM_vis.py), [`FSM_Visulize.py`](analysis/scripts/FSM_Visulize.py) | Visualization for the nine-area lysimeter and field model, respectively. |
| [`just_figures_for_3_D_flux_loop.py`](analysis/scripts/just_figures_for_3_D_flux_loop.py), [`yield_cross_reference_3_d_diagnostic.py`](analysis/scripts/yield_cross_reference_3_d_diagnostic.py), [`viz_style.py`](analysis/scripts/viz_style.py) | Supporting figure, yield and style routines. |
| [`coupled_1_D_diagnostic.py`](analysis/scripts/coupled_1_D_diagnostic.py), [`coupled_1_D_water_balance.py`](analysis/scripts/coupled_1_D_water_balance.py) | One-area diagnostics used by the 1-D controller; the corresponding prebuilt model is not included. |
