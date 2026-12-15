import os
from shutil import copy, copytree
from numpy import arange



def Create_Coupled_Model_Dir(mod_dir,coupled_model_name):
    """Create a directory for a coupled HGS-DSSAT model run

    Parameters:
    mod_dir (str): path to parent directory named after model containing standalone HGS and DSSAT models
    coupled_model_name (str): name for coupled model directory
    
    Returns:
    coupled_mod_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files
    coupled_mod_hgs_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to HGS
    coupled_mod_dssat_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to DSSAT
    coupled_mod_mapping_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to mapping

   """
    # Create directories if they don't exist
    coupled_mod_dir = os.path.join(mod_dir,coupled_model_name)
    try:
        os.mkdir(coupled_mod_dir)
    except:
        print(coupled_mod_dir + ' already exists')
    # Create hgs subdirectory
    coupled_mod_hgs_dir = os.path.join(coupled_mod_dir,'hgs')
    try:
        os.mkdir(coupled_mod_hgs_dir)
    except:
        print(coupled_mod_hgs_dir + ' already exists')
    # Create dssat subdirectory
    coupled_mod_dssat_dir = os.path.join(coupled_mod_dir,'dssat')
    try:
        os.mkdir(coupled_mod_dssat_dir)
    except:
        print(coupled_mod_dssat_dir + ' already exists')
    # Create mapping subdirectory
    coupled_mod_mapping_dir = os.path.join(coupled_mod_dir,'mapping')
    try:
        os.mkdir(coupled_mod_mapping_dir)
    except:
        print(coupled_mod_mapping_dir + ' already exists')
    return coupled_mod_dir,coupled_mod_hgs_dir,coupled_mod_dssat_dir,coupled_mod_mapping_dir



def Get_HGS_Acc_Files(hgs_mod_dir,coupled_mod_hgs_dir,model_name):
    """Copy accessory files from standalone HGS directory into coupled HGS directory

    Parameters:
    hgs_mod_dir (str): path to subdirectory containing standalone HGS model
    coupled_mod_hgs_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to HGS
    model_name (str): standalone hgs grok file name minus .grok

    Returns:
    
   """
    ##  Get file names
    # Load Acc_Files file
    acc_files_path = os.path.join(hgs_mod_dir,'Acc_Files.txt')
    with open(acc_files_path,'r') as file:
        files = [x.strip() for x in file.readlines()]
    for file in files:
        # Paths and copy
        copy(os.path.join(hgs_mod_dir,file),os.path.join(coupled_mod_hgs_dir,file))



def Get_NFMB_Shapefile(hgs_mod_dir,coupled_mod_hgs_dir):
    """Copy props files from HGS

    Parameters:
    hgs_mod_dir (str): path to subdirectory containing standalone HGS model
    coupled_mod_hgs_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to HGS
    shape_name (str): name of shape file minus file extension

    Returns:
    
   """
    shp_list = ['.cpg','.dbf','.shp','.shx']
    shp_list = ['nfmb_shp' + x for x in shp_list]
    for file in shp_list:
        copy(os.path.join(hgs_mod_dir,file),os.path.join(coupled_mod_hgs_dir,file))


def Get_Standalone_Grok_Lines(grok_file_path):
    """Get lines from standalone grok file as a list of python strings

    Parameters:
    grok_file_path (str): full path to grok file

    Returns:
    lines (list): list of strings containing contents of grok file
    
   """
    # Read grok file
    with open(grok_file_path,'r') as file_in:
        lines = file_in.readlines()
    return lines



def Get_Standalone_Grok_Prec_Series(standalone_grok_lines):
    """Get lines containing precipitation series and end day in grok file

    Parameters:
    standalone_grok_lines (list): list of strings containing contents of grok file

    Returns:
    p (list): list of daily p values from HGS
    end_day (int): last day of simulation
    
    """
    # Get start index
    start = standalone_grok_lines.index('!!--Begin Precipitation Time Series Section--\n')
    # Get end index
    end = standalone_grok_lines.index('!!--End Precipitation Time Series Section--\n')
    # Get P Block
    plines = standalone_grok_lines[start:end]
    # Get p series
    start = plines.index('    time value table\n')
    end = plines.index('    end\n')
    # Get time series lines
    tslines = plines[start+1:end]
    # Get Daily P Series
    p = [float(x.split()[1]) for x in tslines]
    # Get end day
    end_day = len(p)
    return p, end_day


def Get_Standalone_Grok_ET_Series(standalone_grok_lines):
    """Get lines containing ET series and end day in grok file, and return modified lines
    with the PET section content replaced by an empty line

    Parameters:
    standalone_grok_lines (list): list of strings containing contents of grok file

    Returns:
    et (list): list of daily ET values from HGS
    end_day (int): last day of simulation
    modified_lines (list): standalone_grok_lines with content between PET section markers replaced by an empty line
    
    """
    # Get start index
    pet_start = standalone_grok_lines.index('!!--Begin PET Time Series Section--\n')
    # Get end index
    pet_end = standalone_grok_lines.index('!!--End PET Time Series Section--\n')
    # Get ET Block
    etlines = standalone_grok_lines[pet_start:pet_end]
    # Get et series
    start = etlines.index('    time value table\n')
    end = etlines.index('    end\n')
    # Get time series lines
    ettslines = etlines[start+1:end]
    # Get Daily ET Series
    et = [float(x.split()[1]) for x in ettslines]
    # Get end day
    end_day = len(et)
    # Build modified lines with empty space between PET section markers
    modified_lines = standalone_grok_lines[:pet_start+1] + ['\n'] + standalone_grok_lines[pet_end:]
    return et, end_day, modified_lines

def CreateETNodalFluxBlock(hnsdb_dict, day, et_duration_h=1, node_list_file=None):
    """Create the HGS grok flux-nodal block for DSSAT ET subtraction.

    Parameters
    ----------
    hnsdb_dict    : dict  — maps HGS node sheets to DSSAT layer indices
    day           : int   — current simulation day (used to name the nflux file)
    et_duration_h : float — duration [hours] over which nflux.txt is applied.
                            Default = 1 (original 1-hour burst, end time = 0.0416664 d).
                            Set to 24 to spread ET uniformly over the full day
                            (end time = 1.0 d), reducing the peak extraction rate by
                            24× and suppressing artificial within-day capillary
                            recovery gradients in the Richards equation.
                            Must match the et_duration_h passed to
                            GenerateNodalFluxTimeValueTableDSSATET so that the
                            rate in nflux.txt integrates to the correct daily volume.
    node_list_file: str or None — partial coupling: name of the file (relative to
                            the hgs run dir, see CouplingModes.WriteCoupledNodeList)
                            holding the GLOBAL node numbers of the coupled nodes on
                            the coupled sheets.  The node set is then built with
                            'choose nodes list' instead of whole 'choose nodes sheet'
                            selections, so only DSSAT nodes receive the ET sink.
                            None (default) = legacy whole-sheet selection.

    Returns
    -------
    nf_lines : list[str] — grok file lines for the flux-nodal ET block
    """
    et_end_d = et_duration_h / 24.0          # end time in fractional days
    et_end_str = f'{et_end_d:.7f}'           # 7 decimal places (e.g. 0.0416664)

    nf_lines = []
    nf_lines.append('!Flux Nodal Block for Coupled Model\n')
    if node_list_file is not None:
        # Partial coupling: explicit global node numbers (coupled nodes x coupled sheets)
        nf_lines.append('choose nodes list\n')
        nf_lines.append('{}\n'.format(node_list_file))
    else:
        # Select all HGS node sheets that belong to the coupled zone
        for sheet in list(hnsdb_dict.keys()):
            nf_lines.append('choose nodes sheet\n')
            nf_lines.append('{}\n'.format(sheet))
    # Create the named node set used by the boundary condition below
    nf_lines.append(
        '\ncreate node set\ncoupled_section\n\n'
        'chosen nodes to tecplot\n\n'
        'clear chosen zones\nclear chosen elements\n'
        'clear chosen nodes\nclear chosen faces\n\n'
    )
    # Flux-nodal boundary condition: rate [m³/d] read from nflux.txt,
    # applied from t=0 to t=et_end_d, then set to zero for the rest of the day.
    nf_lines.append(
        '! Set flux nodal to force DSSAT ET\n'
        'boundary condition\n'
        '    type\n'
        '    flux nodal\n\n'
        '    name\n'
        '    nodal sink\n\n'
        '    node set\n'
        '    coupled_section\n\n'
        '    time file table\n'
        f'    0.0 {day}nflux.txt\n'
        f'    {et_end_str} none\n'
        '    end\n\n'
        '    tecplot output\n\n'
        'end\n\n'
    )
    return nf_lines

def CreateNO3LeachBC(bot_sheet, conc, end_time_d=1.0):
    """Grok block: DSSAT->HGS NO3 leachate as a specified-concentration BC at the
    bottom coupled sheet (route B, flux-averaged concentration).

    Uses the verified inline 'specified concentration' idiom (same as the initial-
    concentration blocks in lys_e_nitrate.grok) so no unverified nodal solute
    mass-flux keyword is needed.  The concentration `conc` [mg N/L] is applied over
    the daily window [0, end_time_d] to the porous-media nodes on `bot_sheet` (the
    top of the HGS-owned transport zone, i.e. the bottom of the DSSAT root zone).

    `conc` is patched per day by the controller via
    ModelInfoExchange.ComputeDSSATDailyNO3LeachConc.

    Parameters
    ----------
    bot_sheet  : int   — lowest coupled sheet (e.g. 4 for the lys_e 13-sheet mesh)
    conc       : float — flux-averaged leachate concentration [mg N/L]
    end_time_d : float — end of the daily application window [d] (default 1.0)

    Returns
    -------
    lines : list[str] — grok file lines for the leach concentration BC
    """
    lines = []
    lines.append('!NO3 Leach BC for Coupled Model (route B: flux-avg concentration)\n')
    lines.append('use domain type\nporous media\n\n')
    lines.append('clear chosen zones\nclear chosen nodes\n'
                 'clear chosen elements\nclear chosen faces\n'
                 'clear chosen segments\n\n')
    lines.append('choose nodes sheet\n{}\n\n'.format(bot_sheet))
    lines.append('! DSSAT NO3 leachate concentration at the bottom of the root\n'
                 '! zone (flux-averaged C = 100*TLeachD/DRAIN, mg N/L).\n')
    lines.append('specified concentration\n1\n0.0 {:.6f} {:.6g}\n\n'.format(
        end_time_d, conc))
    lines.append('clear chosen nodes\n\n')
    return lines


def CreateNO3LeachMassFluxBC(bot_sheet, mdot_total, end_time_d=1.0):
    """Grok block: DSSAT->HGS NO3 leachate as a specified-uniform-mass-flux BC at
    the bottom coupled sheet (route A, direct nodal solute mass delivery).

    Uses the 'specified uniform mass flux' instruction (HGS reference manual
    sec. 2.7.8.2): the TOTAL mass rate [kg N/d] is distributed over the chosen
    nodes weighted by each node's projected CV area — exactly the per-node
    TLeachD_i*A_i/1e4 weighting when TLeachD is uniform across zones (true for
    the 1-D coupled_n_v1 columns).  The injection is passive (no effect on the
    flow solution), so unlike route B there is no concentration lag and no
    zero-concentration guard: the signed DSSAT daily leached mass is delivered
    exactly, including negative (upward/re-entrained) days, which are applied
    as mass extraction.

    `mdot_total` is patched per day by the controller from
    ModelInfoExchange.GenerateDSSATDailyNO3LeachFlux (which also archives the
    per-node rates to {day}nleach.txt for mass accounting).

    Parameters
    ----------
    bot_sheet  : int   — lowest coupled sheet (e.g. 4 for the lys_e 13-sheet mesh)
    mdot_total : float — total NO3-N mass rate over the sheet nodes [kg N/d]
    end_time_d : float — end of the daily application window [d] (default 1.0)

    Returns
    -------
    lines : list[str] — grok file lines for the leach mass-flux BC
    """
    lines = []
    lines.append('!NO3 Leach BC for Coupled Model (route A: uniform mass flux)\n')
    lines.append('use domain type\nporous media\n\n')
    lines.append('clear chosen zones\nclear chosen nodes\n'
                 'clear chosen elements\nclear chosen faces\n'
                 'clear chosen segments\n\n')
    lines.append('choose nodes sheet\n{}\n\n'.format(bot_sheet))
    lines.append('! DSSAT NO3 leached mass rate at the bottom of the root zone\n'
                 '! (total kg N/d, area-distributed over the sheet nodes).\n')
    lines.append('specified uniform mass flux\n1\n0.0 {:.6f} {:.6g}\n\n'.format(
        end_time_d, mdot_total))
    lines.append('clear chosen nodes\n\n')
    return lines


def CreateNO3LeachNodalMassFluxBC(bot_sheet, node_xy_rates, end_time_d=1.0):
    """Grok block: DSSAT->HGS NO3 leachate as PER-NODE specified-mass-flux BCs at
    the bottom coupled sheet (route A, spatially resolved variant).

    Unlike CreateNO3LeachMassFluxBC (one 'specified uniform mass flux' = the
    area-weighted MEAN TLeachD applied everywhere, exact only when all DSSAT
    zones leach at the same per-ha rate), this emits one 'specified mass flux'
    instruction per node (HGS ref manual sec. 2.7.8.2: the value is applied to
    EACH chosen node), selecting each node with 'choose node xy sheet' so every
    node receives exactly its own zone's TLeachD_i*A_i/1e4 rate — required for
    multi-treatment runs where leaching differs per zone (e.g. irrigated vs
    rain-fed). Passive injection, signed rates allowed (negative = extraction).

    Parameters
    ----------
    bot_sheet     : int   — lowest coupled sheet (e.g. 16 for coupled_FSM_n)
    node_xy_rates : iterable of (x, y, mdot) — node x/y [m] on `bot_sheet` and
                    its NO3-N mass rate [kg N/d] (zero-rate nodes are skipped)
    end_time_d    : float — end of the daily application window [d] (default 1.0)

    Returns
    -------
    lines : list[str] — grok file lines for the per-node leach mass-flux BCs
    """
    lines = []
    lines.append('!NO3 Leach BC for Coupled Model (route A: per-node mass flux)\n')
    lines.append('use domain type\nporous media\n\n')
    lines.append('clear chosen zones\nclear chosen nodes\n'
                 'clear chosen elements\nclear chosen faces\n'
                 'clear chosen segments\n\n')
    n_written = 0
    for x, y, mdot in node_xy_rates:
        if mdot == 0.0:
            continue
        lines.append('choose node xy sheet\n{:.6f} {:.6f} {}\n'.format(
            x, y, bot_sheet))
        lines.append('specified mass flux\n1\n0.0 {:.6f} {:.6g}\n'.format(
            end_time_d, mdot))
        lines.append('clear chosen nodes\n\n')
        n_written += 1
    if n_written == 0:
        # all-zero day: keep a valid (no-op) uniform block so the section parses
        lines.append('choose nodes sheet\n{}\n\n'.format(bot_sheet))
        lines.append('specified uniform mass flux\n1\n0.0 {:.6f} 0.0\n\n'.format(
            end_time_d))
        lines.append('clear chosen nodes\n\n')
    return lines


def CreateIrrigationBC(top_sheet, day, irrig_duration_h=24):
    """Grok flux-nodal block for DSSAT irrigation as a POSITIVE subsurface source
    at the top coupled sheet (ponding-free, DSSAT-consistent bucket add).

    Structurally mirrors CreateETNodalFluxBlock, but the rate file {day}irrig.txt
    holds positive m3/d fluid sources (water added), applied over
    [0, irrig_duration_h/24] d then zero for the rest of the day.  The values are
    static (from the WHX FileX *IRRIGATION schedule) and are written by
    ModelInfoExchange.GenerateDailyIrrigationSource.

    Parameters
    ----------
    top_sheet        : int   — highest coupled sheet (top of the root zone, e.g. 13)
    day              : int   — current simulation day (names the {day}irrig.txt file)
    irrig_duration_h : float — window [h] over which irrig.txt is applied (default 24)

    Returns
    -------
    ir_lines : list[str] — grok file lines for the irrigation source block
    """
    end_d = irrig_duration_h / 24.0
    end_str = '{:.7f}'.format(end_d)

    ir_lines = []
    ir_lines.append('!Flux Nodal Block for Coupled Irrigation (subsurface source)\n')
    ir_lines.append('use domain type\nporous media\n\n')
    ir_lines.append('clear chosen zones\nclear chosen nodes\n'
                    'clear chosen elements\nclear chosen faces\n\n')
    ir_lines.append('choose nodes sheet\n{}\n'.format(top_sheet))
    ir_lines.append(
        '\ncreate node set\nirrigation_section\n\n'
        'chosen nodes to tecplot\n\n'
        'clear chosen zones\nclear chosen elements\n'
        'clear chosen nodes\nclear chosen faces\n\n'
    )
    ir_lines.append(
        '! Positive flux nodal = water source (irrigation), rate from file\n'
        'boundary condition\n'
        '    type\n'
        '    flux nodal\n\n'
        '    name\n'
        '    irrigation source\n\n'
        '    node set\n'
        '    irrigation_section\n\n'
        '    time file table\n'
        f'    0.0 {day}irrig.txt\n'
        f'    {end_str} none\n'
        '    end\n\n'
        '    tecplot output\n\n'
        'end\n\n'
    )
    return ir_lines

def CreateNFMBOutputBlock(dm_area_shp_dict):
    """Create grok nodal fluid mass balance blocks from per-zone shapefile paths.

    Generates one 'nodal fluid mass balance from multifeature shp file' grok block
    per entry in dm_area_shp_dict, each pointing to that zone's individual CV
    shapefile.  If a single combined multi-feature shapefile is available (e.g.
    model_2d_cvs.shp), prefer CreateNFMBOutputBlockFromShp for a cleaner single-
    block output that matches the pattern used in coupled_FSM/lys_e_for_FSM*.grok.

    Parameters
    ----------
    dm_area_shp_dict : dict
        Mapping from zone ID → [area_m2, shapefile_path].  The shapefile path may
        include or omit the .shp extension; the extension is stripped automatically
        for HGS compatibility.

    Returns
    -------
    onfmb_lines : list[str]
        Grok file lines; one block per zone.
    """
    onfmb_lines = []
    for key in list(dm_area_shp_dict.keys()):
        shp = dm_area_shp_dict[key][1]
        # HGS requires path without extension
        shp_no_ext = shp[:-4] if shp.lower().endswith('.shp') else shp
        onfmb_lines.append(
            '\n\nnodal fluid mass balance from multifeature shp file\n'
            '{}\n'
            'dssat_id\n\n'.format(shp_no_ext)
        )
    return onfmb_lines


def CreateNFMBOutputBlockFromShp(shp_path, id_field='dssat_id'):
    """Create the grok nodal fluid mass balance block from a multi-feature shapefile.

    Emits a single 'Nodal fluid mass balance for selected nodes from multifeature
    shp file' grok command (matching the validated FSM model).  HGS reads every
    feature in the shapefile and creates one nodal_fluid_mass_balance.{id}.dat
    output file per feature, where {id} is the value of the id_field attribute for
    that feature.

    One block is emitted regardless of how many features the shapefile contains.
    The shapefile path is written without the .shp extension (as required by HGS)
    and relative to the hgs run directory (..\\mapping\\<name>).

    Parameters
    ----------
    shp_path : str
        Absolute or relative path to the multi-feature shapefile (.shp).
        Both .shp and paths without extension are accepted.
    id_field : str, optional
        Name of the shapefile attribute field whose values HGS uses to label each
        output file.  Default: 'dssat_id'.

    Returns
    -------
    onfmb_lines : list[str]
        A one-element list containing the grok block string to append to each
        daily .grok file.
    zone_ids : list
        Ordered list of zone ID values found in the shapefile (one per feature),
        useful for downstream validation against dm_area_shp_dict.

    Raises
    ------
    ValueError
        If id_field is not present in the shapefile attribute table.
    ImportError
        If pyshp (shapefile) is not installed.
    """
    shp_path = os.path.abspath(shp_path)
    # Strip .shp extension for HGS compatibility
    shp_path_no_ext = shp_path[:-4] if shp_path.lower().endswith('.shp') else shp_path
    try:
        import shapefile  # pyshp — install with: pip install pyshp
    except ImportError as exc:
        raise ImportError(
            "pyshp is required for CreateNFMBOutputBlockFromShp. "
            "Install it with: pip install pyshp"
        ) from exc
    sf = shapefile.Reader(shp_path_no_ext)

    # shapefile.fields[0] is the DeletionFlag sentinel — skip it
    field_names = [f[0] for f in sf.fields[1:]]
    if id_field not in field_names:
        raise ValueError(
            "Field '{}' not found in {!r}.  "
            "Available fields: {}".format(id_field, shp_path_no_ext, field_names)
        )
    id_idx  = field_names.index(id_field)
    zone_ids = [rec[id_idx] for rec in sf.records()]

    # Emit a single grok block: HGS iterates all features internally.
    # The field name (id_field) — NOT a value — follows the shapefile path.
    # Match the validated FSM model exactly: the keyword must include
    # 'for selected nodes', and the shapefile path is written relative to the
    # hgs run directory (..\mapping\<name>) rather than as an absolute path.
    mapping_dirname = os.path.basename(os.path.dirname(shp_path_no_ext))
    rel_shp_path = '..' + os.sep + mapping_dirname + os.sep + os.path.basename(shp_path_no_ext)
    onfmb_lines = [
        '\n\nNodal fluid mass balance for selected nodes from multifeature shp file\n'
        '{}\n'
        '{}\n\n'.format(rel_shp_path, id_field)
    ]

    return onfmb_lines, zone_ids


def Create_Daily_Coupled_Grok_File_Day_0(standalone_grok_lines,day,p,ET,onfmb_lines):
    """Create coupled model HGS grok file for day 0 (no DSSAT inputs)

    Parameters:
    standalone_grok_lines (list): list of strings containing contents of grok file
    day (int): day of coupled model simulation for precipitation lookup
    p (list): list of daily p values from HGS
    onfmb_lines (list): list of strings containing contents of grok file nodal fluid mass balance for drainage calculation block

    Returns:
    new_lines (list): list of strings containing contents of new grok file
    
    """
    ##OLF IC Section
    # # Get section start index
    olf_ic_start = standalone_grok_lines.index('!!--Begin OLF Initial Condition Section--\n')
    # Get section end index
    olf_ic_end = standalone_grok_lines.index('!!--End OLF Initial Condition Section--\n')
    # Build OLF IC entry based on day
    #olf_ic_entry = '\ninitial water depth \n0.0\n\n'
    #'\ninitial water depth \n0.0\n\n' '\ninitial head surface elevation\n\n '
    ## P Section
    # Get start index
    pstart = standalone_grok_lines.index('!!--Begin Precipitation Time Series Section--\n')
    # Get end index
    pend = standalone_grok_lines.index('!!--End Precipitation Time Series Section--\n')
    # Build P entry
    pentry = f'    time value table\n    0.0 {p[day]:.5f}\n    end\n'
    ## PET Section - this turns off the PET that was used in the standalone mode, because that will be provided by DSSAT now
    # Get start index
    petstart = standalone_grok_lines.index('!!--Begin PET Time Series Section--\n')
    # Get end index
    petend = standalone_grok_lines.index('!!--End PET Time Series Section--\n')
    etentry = f'    time value table\n    0.0 0\n    end\n'
    ## Solute Transport IC Section
    # Get start index
    sticstart = standalone_grok_lines.index('!!--Begin Solute Transport Initial Concentration Section--\n')
    # Get end index
    sticend = standalone_grok_lines.index('!!--End Solute Transport Initial Concentration Section--\n')
    # # Build IC Entry
    # sticentry = ['! NH4 and NO3 boundary initial concentrations from DSSAT model in root zone and hgs in non-coupled zone\n\n!choose nodes all\n\n!initial concentration from file\n!iconc.txt\n\n']
    ## Output Section
    # Get start index
    ostart = standalone_grok_lines.index('!!--Begin Output Times Section--\n')
    # Get end index
    oend = standalone_grok_lines.index('!!--End Output Times Section--\n')
    # new_lines = standalone_grok_lines[:pstart+1]+[pentry]+standalone_grok_lines[pend:petstart+1]+ [etentry]+ standalone_grok_lines[petend:sticstart+1] + standalone_grok_lines[sticend:ostart+1]+['1.0\nend\n']+standalone_grok_lines[oend:]+onfmb_lines
    new_lines = standalone_grok_lines[:pstart+1]+[pentry]+standalone_grok_lines[pend:pend+2] + standalone_grok_lines[sticend:ostart+1]+['1.0\nend\n']+standalone_grok_lines[oend:]+onfmb_lines
    return new_lines



def Create_Daily_Coupled_Grok_File_Day_N(standalone_grok_lines,day,p,ET,nf_lines,onfmb_lines,model_name):
    """Create coupled model HGS grok file for day n (no DSSAT inputs)

    Parameters:
    standalone_grok_lines (list): list of strings containing contents of grok file
    day (int): day of coupled model simulation for precipitation lookup
    p (list): list of daily p values from HGS
    nf_lines (list): list of strings defining grok file lines for nodal flux ET forcing
    onfmb_lines (list): list of strings containing contents of grok file nodal fluid mass balance for drainage calculation block
    model_name (str): standalone hgs grok file name minus .grok

    Returns:
    new_lines (list): list of strings containing contents of new grok file
    
    """
    ## IC Section
    # Get start index
    icstart = standalone_grok_lines.index('!!--Begin Initial Head Section--\n')
    # Get end index
    icend = standalone_grok_lines.index('!!--End Initial Head Section--\n')
    # Build IC
    icentry = '! Set initial heads from day n-1\nchoose nodes all\n\ninitial head from output file\n{0}_day{1}o.head_pm.0001\n\nclear chosen nodes\n'.format(model_name,day-1)
    ## OLF IC Section
    # Get section start index
    olf_ic_start = standalone_grok_lines.index('!!--Begin OLF Initial Condition Section--\n')
    # Get section end index
    olf_ic_end = standalone_grok_lines.index('!!--End OLF Initial Condition Section--\n')
    # Build OLF IC entry based on day
    olf_ic_entry = ('initial head from output file\n'
                    '{0}_day{1}o.head_olf.0001\n\n').format(model_name, day-1)
    ## Flux Nodal Section
    # Get start index
    fnstart = standalone_grok_lines.index('!!--Begin Flux Nodal for DSSAT ET Section--\n')
    # Get end index
    fnend = standalone_grok_lines.index('!!--End Flux Nodal for DSSAT ET Section--\n')
    # Build FN - leave empty line between markers
    #fnentry = ['\n']
    fnentry =nf_lines
    ## P Section
    # Get start index
    pstart = standalone_grok_lines.index('!!--Begin Precipitation Time Series Section--\n')
    # Get end index
    pend = standalone_grok_lines.index('!!--End Precipitation Time Series Section--\n')
    # Build P entry
    pentry = f'    time value table\n    0.0 {p[day]:.5f}\n    end\n'
    ## PET Section - this turns off the PET that was used in the standalone mode, because that will be provided by DSSAT now
    # Get start index
    petstart = standalone_grok_lines.index('!!--Begin PET Time Series Section--\n')
    # Get end index
    petend = standalone_grok_lines.index('!!--End PET Time Series Section--\n')

    etentry = f'    time value table\n    0.0 {ET[day]:.5f}\n    0.0416664 0\n    end\n'
    
    ## Solute Transport IC Section
    # Get start index
    sticstart = standalone_grok_lines.index('!!--Begin Solute Transport Initial Concentration Section--\n')
    # Get end index
    sticend = standalone_grok_lines.index('!!--End Solute Transport Initial Concentration Section--\n')
    # # Build IC Entry
    # sticentry = ['! NH4 and NO3 boundary initial concentrations from DSSAT model in root zone and hgs in non-coupled zone\n\n!choose nodes all\n\n!initial concentration from file\n!iconc.txt\n\n']
    ## Output Section
    # Get start index
    ostart = standalone_grok_lines.index('!!--Begin Output Times Section--\n')
    # Get end index
    oend = standalone_grok_lines.index('!!--End Output Times Section--\n')
    # Build O entry
    oentry = '1.0\nend\n'
    # new_lines = standalone_grok_lines[:icstart+1]+[icentry]+standalone_grok_lines[icend:fnstart+1]+fnentry+standalone_grok_lines[fnend:pstart+1]+[pentry]+standalone_grok_lines[pend:petstart+1]+[etentry]+ standalone_grok_lines[petend:sticstart+1]+standalone_grok_lines[sticend:ostart+1]+[oentry]+standalone_grok_lines[oend:]+onfmb_lines
    new_lines = standalone_grok_lines[:icstart+1]+[icentry]+standalone_grok_lines[icend:fnstart+1]+fnentry+standalone_grok_lines[fnend:olf_ic_start+1]+[olf_ic_entry]+standalone_grok_lines[olf_ic_end:pstart+1]+[pentry]+standalone_grok_lines[pend:pend+2]+standalone_grok_lines[sticend:ostart+1]+[oentry]+standalone_grok_lines[oend:]+onfmb_lines
    return new_lines



def Write_Coupled_Grok_File(new_lines,day,coupled_mod_hgs_dir,model_name):
    """Create coupled model HGS grok file for day n (no DSSAT inputs)

    Parameters:
    new_lines (list): list of strings containing contents of new grok file
    day (int): day of coupled model simulation for precipitation lookup
    coupled_mod_hgs_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to HGS
    model_name (str): standalone hgs grok file name minus .grok

    Returns:
    
    """
    new_grok_name = model_name + '_day{}'.format(day) + '.grok'
    new_grok_path = os.path.join(coupled_mod_hgs_dir,new_grok_name)
    with open(new_grok_path,'w') as file:
        for entry in new_lines:
            file.write(entry)


def Get_DSSAT_Model_Files(dssat_mod_dir,coupled_mod_dssat_dir,dm_area_shp_dict):
    """Copy model files from DSSAT into each DSSAT zone model firectory

    Parameters:
    dssat_mod_dir (str): path to subdirectory containing standalone DSSAT model
    coupled_mod_dssat_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to DSSAT
    dm_area_shp_dict (dict): dictionary detailing area and shapefile path for each DSSAT model's associated nodal control volume

    Returns:
    
   """
    ## Make DSSAT zone model directory
    # Get all DSSAT Zone ID Values
    ID_Vals = list(dm_area_shp_dict.keys())
    # Iterate to make directories and copy files
    for id in ID_Vals:
        # Make zone subdirectory
        zone_dir = os.path.join(coupled_mod_dssat_dir,str(id))
        try:
            os.mkdir(zone_dir)
        except:
            print(zone_dir + ' already exists')
        # Copy in necessary DSSAT files
        for file in os.listdir(dssat_mod_dir):
            print(file)
            if ('.' in file) & (not ('.OUT' in file)):
                print(file)
                copy(os.path.join(dssat_mod_dir,file),os.path.join(zone_dir,file))
            elif file == 'ET.OUT':
                print(file)
                copy(os.path.join(dssat_mod_dir,file),os.path.join(zone_dir,file))
        # Make data directory to store coupling data
        zone_data_dir = os.path.join(zone_dir,'data')
        try:
            os.mkdir(zone_data_dir)
        except:
            print(zone_data_dir + ' already exists')


def Build_Coupled_Model_Files(mod_dir, model_name, coupled_model_name,
                              hgs_mod_dir, dssat_mod_dir,
                              hnsdb_dict, dm_area_shp_dict,
                              et_duration_h=24,
                              nfmb_shp_path=None):
    """Create coupled model daily HGS grok files

    Parameters:
    mod_dir (str): path to parent directory named after model containing standalone HGS and DSSAT models
    model_name (str): standalone hgs grok file name minus .grok
    coupled_model_name (str): name under which to store all coupled model files
    hgs_mod_dir (str): path to standalone hgs model
    dssat_mod_dir (str): path to standalone dssat model
    hnsdb_dict (dict): maps HGS node sheets to DSSAT borders
    dm_area_shp_dict (dict): dictionary detailing area and shapefile path for each DSSAT model's associated nodal control volume
    et_duration_h (float): hours over which the ET nodal flux is applied each day.
                           Default=24 to spread ET uniformly over the full day;
                           must match the value passed to
                           GenerateNodalFluxTimeValueTableDSSATET.
    nfmb_shp_path (str or None): path to the multi-feature shapefile (.shp) whose
                           features define the nodal fluid mass balance zones
                           (one zone per shapefile feature, identified by the
                           'dssat_id' attribute field).  When provided, HGS will
                           write fluid_mass_balance.{id}.dat for every feature in
                           the shapefile.  When None, no fluid mass balance blocks
                           are appended (legacy / debug mode).

    Returns:
    coupled_mod_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files
    coupled_mod_hgs_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to HGS
    coupled_mod_dssat_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to DSSAT
    coupled_mod_mapping_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to mapping
    
    """
    ## Build Coupled Model
    # Create Directory Structure
    coupled_mod_dir,coupled_mod_hgs_dir,coupled_mod_dssat_dir,coupled_mod_mapping_dir = Create_Coupled_Model_Dir(mod_dir,coupled_model_name)
    # Get grok file path
    grok_file_path = os.path.join(hgs_mod_dir,model_name + '.grok')
    # Copy over necessary hgs files
    Get_HGS_Acc_Files(hgs_mod_dir,coupled_mod_hgs_dir,model_name)
    # Copy over DSSAT model into zone directories
    Get_DSSAT_Model_Files(dssat_mod_dir,coupled_mod_dssat_dir,dm_area_shp_dict)
    # Get standalone model grok lines and Prec series
    standalone_grok_lines = Get_Standalone_Grok_Lines(grok_file_path)
    P, End_Day = Get_Standalone_Grok_Prec_Series(standalone_grok_lines)
    ET, End_Day, standalone_grok_lines = Get_Standalone_Grok_ET_Series(standalone_grok_lines)
    # Build fluid mass balance grok blocks from the multi-feature shapefile.
    # Each shapefile feature produces one block → one fluid_mass_balance.{id}.dat
    # output file per DSSAT zone.  Falls back to empty if no shapefile is provided.
    if nfmb_shp_path is not None:
        onfmb_lines, zone_ids = CreateNFMBOutputBlockFromShp(nfmb_shp_path)
        print('NFMB blocks generated for {} zones: {}'.format(len(zone_ids), zone_ids))
    else:
        onfmb_lines = ['']
    # Iterate through days to build daily hgs models
    for day in arange(0,End_Day):
        # Day 0 model
        if day == 0:
            # Build text lines
            new_lines = Create_Daily_Coupled_Grok_File_Day_0(standalone_grok_lines,day,P,ET,onfmb_lines)
            # Write out
            Write_Coupled_Grok_File(new_lines,day,coupled_mod_hgs_dir,model_name)
        # All other Day models
        else:
            # Build text lines
            nf_lines = CreateETNodalFluxBlock(hnsdb_dict, day, et_duration_h=et_duration_h)
            new_lines = Create_Daily_Coupled_Grok_File_Day_N(standalone_grok_lines,day,P,ET,nf_lines,onfmb_lines,model_name)
            # Write out
            Write_Coupled_Grok_File(new_lines,day,coupled_mod_hgs_dir,model_name)
    return coupled_mod_dir,coupled_mod_hgs_dir,coupled_mod_dssat_dir,coupled_mod_mapping_dir


# =====================================================================================
# coupled_n_v1: 1-D nitrate transport + irrigation coupling build functions
# -------------------------------------------------------------------------------------
# These mirror the water-only builders above but PRESERVE the solute definition and
# the Solute Transport Initial Concentration section (the water-only builders drop
# them).  Each grok section is replaced independently via its !!--Begin/End--!! marker
# pair, so any content outside a marker pair (e.g. the active `solute ... end solute`
# block in lys_e_n.grok) is left untouched.
# =====================================================================================

def _replace_between(lines, begin_marker, end_marker, block):
    """Return a copy of `lines` with the content strictly between `begin_marker` and
    `end_marker` replaced by the strings in `block` (both markers are preserved).

    Parameters
    ----------
    lines        : list[str] — grok file lines
    begin_marker : str       — exact begin marker line (incl. trailing newline)
    end_marker   : str       — exact end marker line (incl. trailing newline)
    block        : list[str] — replacement lines (each should end in '\\n')

    Returns
    -------
    list[str] — new list with the section content replaced
    """
    b = lines.index(begin_marker)
    e = lines.index(end_marker)
    return lines[:b + 1] + list(block) + lines[e:]


def _replace_between_if_present(lines, begin_marker, end_marker, block):
    """Like _replace_between but a no-op when the markers are absent (used for
    the per-mode PET tables, which only exist for modes that have faces)."""
    if begin_marker not in lines or end_marker not in lines:
        return lines
    return _replace_between(lines, begin_marker, end_marker, block)


def _apply_mode_blocks(lines, mode_blocks):
    """Partial coupling: splice the generated ET-zone and PET-BC blocks into the
    template's ET Zones / PET BC marker sections (CouplingModes constants)."""
    from .CouplingModes import ET_ZONES_BEGIN, ET_ZONES_END, PET_BC_BEGIN, PET_BC_END
    lines = _replace_between(lines, ET_ZONES_BEGIN, ET_ZONES_END, mode_blocks['et_zones'])
    lines = _replace_between(lines, PET_BC_BEGIN, PET_BC_END, mode_blocks['pet_bc'])
    return lines


def Create_Daily_Coupled_N_Grok_File_Day_0(standalone_grok_lines, day, p, ET,
                                           onfmb_lines, top_sheet, bot_sheet,
                                           irrig_duration_h=24, mode_blocks=None):
    """Build the day-0 coupled_n_v1 grok file (transport-enabled, no DSSAT restart).

    Day 0 uses the standalone spin-up initial head / OLF condition, no ET nodal flux,
    the day-0 irrigation source, a zero NO3 leach mass-flux BC placeholder (route A),
    and a zeroed solute initial concentration (the coupled sheets start free of
    nitrate; DSSAT owns the root-zone N and the leach BC injects nitrate mass from
    day 1 onward).

    Parameters
    ----------
    standalone_grok_lines : list[str] — lines of the lys_e_n.grok transport template
    day                   : int       — simulation day (0)
    p                     : list       — daily precipitation series [mm]
    ET                    : list       — daily ET series (unused on day 0; PET off)
    onfmb_lines           : list[str] — nodal fluid mass balance blocks to append
    top_sheet             : int        — highest coupled sheet (irrigation source)
    bot_sheet             : int        — lowest coupled sheet (leach concentration BC)
    irrig_duration_h      : float      — irrigation application window [h]
    mode_blocks           : dict or None — partial coupling (CouplingModes.
                            PrepareModeContext): {'et_zones': lines, 'pet_bc': lines}.
                            The PET of hgs_et faces is the full daily PET from day 0
                            on (HGS-native ET does not wait for DSSAT); the legacy
                            DSSAT-face PET stays OFF on day 0 as before.

    Returns
    -------
    list[str] — lines of the day-0 coupled grok file
    """
    lines = list(standalone_grok_lines)
    if mode_blocks is not None:
        lines = _apply_mode_blocks(lines, mode_blocks)
        lines = _replace_between_if_present(
            lines,
            '!!--Begin PET HGS Time Series Section--\n',
            '!!--End PET HGS Time Series Section--\n',
            ['    time value table\n    0.0 {:.7f}\n    end\n'.format(ET[day])])
        pet_replace = _replace_between_if_present
    else:
        pet_replace = _replace_between
    # Precipitation
    lines = _replace_between(
        lines,
        '!!--Begin Precipitation Time Series Section--\n',
        '!!--End Precipitation Time Series Section--\n',
        ['    time value table\n    0.0 {:.5f}\n    end\n'.format(p[day])])
    # PET off (DSSAT provides ET; day-0 has no ET nodal flux either)
    lines = pet_replace(
        lines,
        '!!--Begin PET Time Series Section--\n',
        '!!--End PET Time Series Section--\n',
        ['    time value table\n    0.0 0\n    end\n'])
    # Irrigation source (day 0)
    lines = _replace_between(
        lines,
        '!!--Begin Irrigation Section--\n',
        '!!--End Irrigation Section--\n',
        CreateIrrigationBC(top_sheet, day, irrig_duration_h=irrig_duration_h))
    # Solute IC: coupled sheets start at 0 (DSSAT owns root-zone N)
    lines = _replace_between(
        lines,
        '!!--Begin Solute Transport Initial Concentration Section--\n',
        '!!--End Solute Transport Initial Concentration Section--\n',
        ['clear chosen nodes\nchoose nodes all\n\ninitial concentration\n0.0\n\n'
         'clear chosen nodes\n'])
    # NO3 leach BC placeholder (mass rate 0 on day 0; controller patches day >= 1)
    lines = _replace_between(
        lines,
        '!!--Begin NO3 Leach BC Section--\n',
        '!!--End NO3 Leach BC Section--\n',
        CreateNO3LeachMassFluxBC(bot_sheet, 0.0))
    # Output at end of day
    lines = _replace_between(
        lines,
        '!!--Begin Output Times Section--\n',
        '!!--End Output Times Section--\n',
        ['1.0\nend\n'])
    return lines + list(onfmb_lines)


def Create_Daily_Coupled_N_Grok_File_Day_N(standalone_grok_lines, day, p, ET,
                                           nf_lines, onfmb_lines, model_name,
                                           top_sheet, bot_sheet,
                                           irrig_duration_h=24, mode_blocks=None):
    """Build a day-N (N>=1) coupled_n_v1 grok file (transport-enabled, DSSAT restart).

    Restarts head, OLF depth and NO3 concentration from the previous day's output,
    applies the DSSAT ET nodal flux, the day-N irrigation source, and a zero NO3
    leach mass-flux BC placeholder (route A: the controller patches the real daily
    total mass rate into the !!--Begin/End NO3 Leach BC Section--!! markers each day).

    Parameters
    ----------
    standalone_grok_lines : list[str] — lines of the lys_e_n.grok transport template
    day                   : int       — simulation day (>=1)
    p                     : list       — daily precipitation series [mm]
    ET                    : list       — daily ET series (PET burst, matches water model)
    nf_lines              : list[str] — ET nodal flux block (CreateETNodalFluxBlock)
    onfmb_lines           : list[str] — nodal fluid mass balance blocks to append
    model_name            : str        — base grok name (e.g. 'lys_e_n') for restart files
    top_sheet             : int        — highest coupled sheet (irrigation source)
    bot_sheet             : int        — lowest coupled sheet (leach concentration BC)
    irrig_duration_h      : float      — irrigation application window [h]
    mode_blocks           : dict or None — partial coupling (see Day_0 builder).
                            hgs_et faces get the full daily PET ET[day] over the
                            whole day; dssat faces keep the legacy 1-h PET burst.

    Returns
    -------
    list[str] — lines of the day-N coupled grok file
    """
    lines = list(standalone_grok_lines)
    if mode_blocks is not None:
        lines = _apply_mode_blocks(lines, mode_blocks)
        lines = _replace_between_if_present(
            lines,
            '!!--Begin PET HGS Time Series Section--\n',
            '!!--End PET HGS Time Series Section--\n',
            ['    time value table\n    0.0 {:.7f}\n    end\n'.format(ET[day])])
        pet_replace = _replace_between_if_present
    else:
        pet_replace = _replace_between
    # Initial head restart from day N-1
    icentry = ('! Set initial heads from day n-1\nchoose nodes all\n\n'
               'initial head from output file\n{0}_day{1}o.head_pm.0001\n\n'
               'clear chosen nodes\n').format(model_name, day - 1)
    lines = _replace_between(
        lines,
        '!!--Begin Initial Head Section--\n',
        '!!--End Initial Head Section--\n',
        [icentry])
    # ET nodal flux (DSSAT-provided ET)
    lines = _replace_between(
        lines,
        '!!--Begin Flux Nodal for DSSAT ET Section--\n',
        '!!--End Flux Nodal for DSSAT ET Section--\n',
        nf_lines)
    # Irrigation source (day N)
    lines = _replace_between(
        lines,
        '!!--Begin Irrigation Section--\n',
        '!!--End Irrigation Section--\n',
        CreateIrrigationBC(top_sheet, day, irrig_duration_h=irrig_duration_h))
    # OLF head restart from day N-1
    olf_ic_entry = ('initial head from output file\n'
                    '{0}_day{1}o.head_olf.0001\n\n').format(model_name, day - 1)
    lines = _replace_between(
        lines,
        '!!--Begin OLF Initial Condition Section--\n',
        '!!--End OLF Initial Condition Section--\n',
        [olf_ic_entry])
    # Precipitation
    lines = _replace_between(
        lines,
        '!!--Begin Precipitation Time Series Section--\n',
        '!!--End Precipitation Time Series Section--\n',
        ['    time value table\n    0.0 {:.5f}\n    end\n'.format(p[day])])
    # PET burst then off (matches validated water Day_N; ET also via nodal flux)
    lines = pet_replace(
        lines,
        '!!--Begin PET Time Series Section--\n',
        '!!--End PET Time Series Section--\n',
        ['    time value table\n    0.0 {:.5f}\n    0.0416664 0\n    end\n'.format(ET[day])])
    # Solute NO3 IC: restart concentration from previous day output
    sticentry = ('! Restart NO3 concentration from previous day output\n'
                 'clear chosen nodes\nchoose nodes all\n\n'
                 'initial concentration from output file\n'
                 '{0}_day{1}o.conc_pm.NO3.0001\n\nclear chosen nodes\n').format(
        model_name, day - 1)
    lines = _replace_between(
        lines,
        '!!--Begin Solute Transport Initial Concentration Section--\n',
        '!!--End Solute Transport Initial Concentration Section--\n',
        [sticentry])
    # NO3 leach BC placeholder (controller patches the daily total mass rate)
    lines = _replace_between(
        lines,
        '!!--Begin NO3 Leach BC Section--\n',
        '!!--End NO3 Leach BC Section--\n',
        CreateNO3LeachMassFluxBC(bot_sheet, 0.0))
    # Output at end of day
    lines = _replace_between(
        lines,
        '!!--Begin Output Times Section--\n',
        '!!--End Output Times Section--\n',
        ['1.0\nend\n'])
    return lines + list(onfmb_lines)


def Build_Coupled_N_Model_Files(mod_dir, model_name, coupled_model_name,
                                hgs_mod_dir, dssat_mod_dir,
                                hnsdb_dict, dm_area_shp_dict,
                                top_sheet, bot_sheet,
                                et_duration_h=1, irrig_duration_h=24,
                                nfmb_shp_path=None, mode_ctx=None):
    """Create the daily coupled_n_v1 HGS grok files (nitrate transport + irrigation).

    Mirrors Build_Coupled_Model_Files but uses the transport-enabled builders
    (Create_Daily_Coupled_N_Grok_File_Day_0/_N) and the lys_e_n.grok template.

    Parameters
    ----------
    mod_dir            : str  — parent model directory (contains standalone HGS+DSSAT)
    model_name         : str  — standalone transport grok base name (e.g. 'lys_e_n')
    coupled_model_name : str  — name for the coupled model directory (e.g. 'coupled_n_v1')
    hgs_mod_dir        : str  — path to the standalone HGS model (holds lys_e_n.grok)
    dssat_mod_dir      : str  — path to the standalone DSSAT model
    hnsdb_dict         : dict — HGS-node-sheet -> DSSAT-layer-below map (ET flux zones)
    dm_area_shp_dict   : dict — per-zone area/shapefile map (DSSAT zone directories)
    top_sheet          : int  — highest coupled sheet (irrigation source, e.g. 13)
    bot_sheet          : int  — lowest coupled sheet (NO3 leach BC, e.g. 4)
    et_duration_h      : float — ET nodal-flux window [h] (must match the controller)
    irrig_duration_h   : float — irrigation window [h] (must match the controller)
    nfmb_shp_path      : str or None — multifeature CV shapefile for fluid mass balance
    mode_ctx           : dict or None — partial coupling context
                         (CouplingModes.PrepareModeContext): the ET nodal sink is
                         built from mode_ctx['node_list_file'] and the ET-zone /
                         PET-BC template sections are replaced by the generated
                         per-mode blocks.  None = legacy (every node coupled).

    Returns
    -------
    (coupled_mod_dir, coupled_mod_hgs_dir, coupled_mod_dssat_dir, coupled_mod_mapping_dir)
    """
    # Create directory structure
    coupled_mod_dir, coupled_mod_hgs_dir, coupled_mod_dssat_dir, coupled_mod_mapping_dir = \
        Create_Coupled_Model_Dir(mod_dir, coupled_model_name)
    # Standalone transport grok path
    grok_file_path = os.path.join(hgs_mod_dir, model_name + '.grok')
    # Copy over the accessory HGS files and the DSSAT zone directories
    Get_HGS_Acc_Files(hgs_mod_dir, coupled_mod_hgs_dir, model_name)
    Get_DSSAT_Model_Files(dssat_mod_dir, coupled_mod_dssat_dir, dm_area_shp_dict)
    # Parse the standalone grok for precipitation and ET series
    standalone_grok_lines = Get_Standalone_Grok_Lines(grok_file_path)
    P, End_Day = Get_Standalone_Grok_Prec_Series(standalone_grok_lines)
    ET, End_Day, standalone_grok_lines = Get_Standalone_Grok_ET_Series(standalone_grok_lines)
    # Nodal fluid mass balance blocks (one per DSSAT zone) for drainage tracking
    if nfmb_shp_path is not None:
        onfmb_lines, zone_ids = CreateNFMBOutputBlockFromShp(nfmb_shp_path)
        print('NFMB blocks generated for {} zones: {}'.format(len(zone_ids), zone_ids))
    else:
        onfmb_lines = ['']
    mode_blocks = None
    node_list_file = None
    if mode_ctx is not None:
        mode_blocks = {'et_zones': mode_ctx['et_zones'], 'pet_bc': mode_ctx['pet_bc']}
        node_list_file = mode_ctx['node_list_file']
    # Iterate through days to build the daily transport grok files
    for day in arange(0, End_Day):
        if day == 0:
            new_lines = Create_Daily_Coupled_N_Grok_File_Day_0(
                standalone_grok_lines, day, P, ET, onfmb_lines,
                top_sheet, bot_sheet, irrig_duration_h=irrig_duration_h,
                mode_blocks=mode_blocks)
        else:
            if mode_ctx is not None and node_list_file is None:
                # no DSSAT nodes at all: HGS-only run, no ET nodal sink block
                nf_lines = ['! No DSSAT nodes in the node-mode table: no ET nodal sink\n']
            else:
                nf_lines = CreateETNodalFluxBlock(hnsdb_dict, day, et_duration_h=et_duration_h,
                                                  node_list_file=node_list_file)
            new_lines = Create_Daily_Coupled_N_Grok_File_Day_N(
                standalone_grok_lines, day, P, ET, nf_lines, onfmb_lines, model_name,
                top_sheet, bot_sheet, irrig_duration_h=irrig_duration_h,
                mode_blocks=mode_blocks)
        Write_Coupled_Grok_File(new_lines, day, coupled_mod_hgs_dir, model_name)
    return coupled_mod_dir, coupled_mod_hgs_dir, coupled_mod_dssat_dir, coupled_mod_mapping_dir