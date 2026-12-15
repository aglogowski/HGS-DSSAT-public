import pandas as pd
import geopandas as gpd
from shapely import Point,Polygon
import pickle as pkl
import numpy as np
import os

def GenerateMappingShapefiles(hgs_mod_dir,coupled_mod_mapping_dir,model_name):
    """Generate Shapefile of HGS nodes and control volumes to assist in mapping process used to link DSSAT models to HGS zones.

    Parameters:
    hgs_mod_dir (str): path to subdirectory containing stand alone  HGS model files 
    coupled_mod_mapping_dir (str): path to subdirectory containing all coupled HGS-DSSAT model files that relate to mapping
    model_name (str): standalone hgs grok file name minus .grok

    Returns:
    node_shapefile_path (str): path to shapefile of HGS nodes
    all_cv_shapefile_path (str): path to shapefile of HGS nodal control volumes
    
    """
    # Look in grok file for gen interactive layers section
    # Get grok file path
    grok_file_path = os.path.join(hgs_mod_dir,model_name + '.grok')
    # Read grok file
    with open(grok_file_path,'r') as file_in:
        lines = file_in.readlines()
    # Find index of mesh generation section start
    ind = lines.index('    generate variable rectangles\n')
    # Iterate to find number of x dimensions
    i = ind
    x_dim = 0
    while x_dim == 0:
        i+=1
        if len(lines[i].strip()) > 0:
            # Remove whitespace and split by space to remove comments after value
            x_dim = int(lines[i].strip().split(' ')[0])
    print('x dim is ' + str(x_dim))
    # Iterate to populate node x coordinates
    node_xs = []
    for i in range(i+1,i+1+x_dim):
        node_xs.append(float(lines[i].strip()))
    print(node_xs)
    # Iterate to find number of y dimensions
    ind = i+x_dim+2
    y_dim = 0
    while y_dim == 0:
        i+=1
        if len(lines[i].strip()) > 0:
            # Remove whitespace and split by space to remove comments after value
            y_dim = int(lines[i].strip().split(' ')[0])
    print('y dim is ' + str(y_dim))
    # Iterate to populate node y coordinates
    node_ys = []
    for i in range(i+1,i+1+y_dim):
        node_ys.append(float(lines[i].strip()))
    print(node_ys)
    # Make shapefile of nodes with geopandas
    coords = []
    node_id = []
    dssat_id = []
    for j,y in enumerate(node_ys):
        for i,x in enumerate(node_xs):
            node_id.append(str((i+1) + ((j)*x_dim)))
            coords.append(Point([x,y]))
            dssat_id.append(str((i+1) + ((j)*x_dim))) # CHANGE TO KEEP THIS FIELD BLANK
    df = pd.DataFrame.from_dict(data = {'node_id':node_id,'dssat_id':dssat_id,'geometry':coords})
    gdf = gpd.GeoDataFrame(df, geometry = 'geometry')
    node_shapefile_path = os.path.join(coupled_mod_mapping_dir,'model_2d_nodes.shp')
    gdf.to_file(node_shapefile_path)
    # Make shapefile of control volumes
    coords = []
    node_id = []
    dssat_id = []
    area = []
    x_st_ind = 0
    x_end_ind = len(node_xs)-1
    y_st_ind = 0
    y_end_ind = len(node_ys)-1
    for j,y in enumerate(node_ys):
        for i,x in enumerate(node_xs):
            # print(i,j)
            x1 = 0
            x2 = 0
            y1 = 0
            y2 = 0
            # Get x1
            if i == x_st_ind:
                x1 = node_xs[0]
            else:
                x1 = (node_xs[i] + node_xs[i-1])/(2)
            # Get x2
            if i == x_end_ind:
                x2 = node_xs[-1]
            else:
                x2 = (node_xs[i+1] + node_xs[i])/(2)
            # Get y1
            if j == y_st_ind:
                y1 = node_ys[0]
            else:
                y1 = (node_ys[j] + node_ys[j-1])/(2)
            # Get y2
            if j == y_end_ind:
                y2 = node_ys[-1]
            else:
                y2 = (node_ys[j+1] + node_ys[j])/(2)
            # print(x1,x2,y1,y2)
            poly = Polygon([(x1,y1),(x1,y2,),(x2,y2,),(x2,y1),(x1,y1)])
            coords.append(poly)
            node_id.append(str((i+1) + ((j)*x_dim)))
            dssat_id.append(str((i+1) + ((j)*x_dim))) # CHANGE TO KEEP THIS FIELD BLANK
            area.append(poly.area)
    df = pd.DataFrame.from_dict(data = {'node_id':node_id,'dssat_id':dssat_id,'geometry':coords,'area':area})
    gdf = gpd.GeoDataFrame(df, geometry = 'geometry')
    all_cv_shapefile_path = os.path.join(coupled_mod_mapping_dir,'model_2d_cvs.shp')
    gdf.to_file(all_cv_shapefile_path)
    return node_shapefile_path,all_cv_shapefile_path

def DevelopVerticalMapping(dssat_layers,hgs_layers):
    """Develop dictionaries defining the vertical mapping used to link the coupled zone in HGS and DSSAT

    Parameters:
    dssat_layers (int): number of layers in standalone dssat model
    hgs_layers (int): number of layers in standalone hgs model


    Returns:
    dlhl_dict (dict): maps DSSAT layers to HGS layers
    hldl_dict (dict): maps HGS layers to DSSAT layers
    hnsdb_dict (dict): maps HGS node sheets to DSSAT borders
    dlhnsud_dict (dict): maps DSSAT layers to HGS up and down node sheets
    
    """
    # Map DSSAT Layers to HGS Layers 
    dlhl_dict = {}
    hldl_dict = {}
    for i in range(dssat_layers):
        # back to 1-based
        i += 1
        # HGS Layer numbering in reverse order
        j = hgs_layers - (i - 1)
        dlhl_dict[i] = j
        hldl_dict[j] = i
    # Map HGS Node Sheets to DSSAT Borders
    hnsdb_dict = {}
    # One more border than there are layers
    dssat_bords = dssat_layers + 1
    for i in range(dssat_bords):
        # back to 1-based
        i += 1
        # HGS Node Sheet numbering in reverse order. One more node sheet than there are layers
        j = (hgs_layers + 1) - (i-1)
        hnsdb_dict[j] = i
    # Map DSSAT Layers to HGS Up and Down Node Sheets
    dlhnsud_dict = {}
    for i in range(dssat_layers+1):
        # back to 1-based
        i += 1
        # HGS Node sheet numbering in reverse order. One more node sheet than there are layers
        j_up = (hgs_layers + 1) - (i-1)
        j_dn = (hgs_layers + 1) - (i)
        dlhnsud_dict[i] = [j_up,j_dn]
    return dlhl_dict,hldl_dict,hnsdb_dict,dlhnsud_dict

def ParseGrokLayerElevations(grok_file_path, coupled_layer_name):
    """Parse a HGS .grok file and return node-sheet z-elevations for the named coupled layer.

    In HGS CVFE the layer-based fluid mass balance file reports fluxes QV-{i} at CV faces
    located at the midpoint between consecutive node sheets, NOT at the node-sheet elevations
    that define the DSSAT layer boundaries.  This half-element offset is largest for thin
    near-surface layers.  To correct for it in GenerateDSSATDailyDRNHGSVWCDiff, the actual
    z-elevations of every node sheet in the coupled layer (including its bottom boundary
    shared with the layer below) must be known.

    The function reads the 'generate layers interactive' block in the grok file and locates
    the 'new layer' block whose 'layer name' matches coupled_layer_name.  It then accumulates
    the absolute z-elevations of all node sheets that bound that layer using the
    'proportional sublayering' thicknesses and the base elevation of that layer.

    Parameters:
    grok_file_path (str): absolute path to the .grok file (template or daily copy).
    coupled_layer_name (str): name given to the coupled HGS layer in the grok file,
        e.g. 'Coup'.

    Returns:
    hnsz_dict (dict): maps HGS node sheet number (1-based, starting from the bottom
        of the whole model) to its z-elevation in metres.  Only sheets that bound the
        coupled layer are included (bottom boundary sheet through top sheet).
    hnsz_list (list): the same elevations as an ordered list (bottom to top).
    """
    with open(grok_file_path, 'r') as f:
        lines = f.readlines()
    # Strip lines for easy comparison
    stripped = [l.strip().lower() for l in lines]

    # ----------------------------------------------------------------
    # Step 1: find the base elevation of the whole model
    # ----------------------------------------------------------------
    base_elev = 0.0
    for idx, s in enumerate(stripped):
        if s == 'base elevation':
            # next non-blank keyword is 'elevation constant' then the value
            for j in range(idx + 1, len(stripped)):
                if stripped[j] == 'elevation constant':
                    for k in range(j + 1, len(stripped)):
                        if stripped[k]:
                            base_elev = float(stripped[k].split()[0])
                            break
                    break
            break

    # ----------------------------------------------------------------
    # Step 2: collect all 'new layer' blocks in order so we know how
    #         many node sheets precede the coupled layer
    # ----------------------------------------------------------------
    # Each entry: {'name': str, 'n_sublayers': int, 'thicknesses': list, 'top_elev': float}
    layer_blocks = []
    i = 0
    while i < len(stripped):
        if stripped[i] == 'new layer':
            block = {}
            j = i + 1
            while j < len(stripped) and stripped[j] != 'end ! new layer' and stripped[j] != 'end':
                if stripped[j] == 'layer name':
                    # name is on the next non-blank line
                    for k in range(j + 1, len(stripped)):
                        if stripped[k]:
                            block['name'] = stripped[k]
                            j = k
                            break
                elif stripped[j] == 'proportional sublayering':
                    # number of sublayers on next non-blank line, then that many thickness values
                    for k in range(j + 1, len(stripped)):
                        if stripped[k]:
                            n_sub = int(stripped[k].split()[0])
                            block['n_sublayers'] = n_sub
                            thicknesses = []
                            for m in range(k + 1, k + 1 + n_sub):
                                thicknesses.append(float(stripped[m].split()[0]))
                            block['thicknesses'] = thicknesses
                            j = k + n_sub
                            break
                elif stripped[j] == 'elevation constant':
                    for k in range(j + 1, len(stripped)):
                        if stripped[k]:
                            block['top_elev'] = float(stripped[k].split()[0])
                            j = k
                            break
                j += 1
            layer_blocks.append(block)
            i = j
        i += 1

    # ----------------------------------------------------------------
    # Step 3: walk through layers in order, accumulating node sheet
    #         numbers and elevations, and extract the coupled layer
    # ----------------------------------------------------------------
    sheet_number = 1          # bottom of whole model = sheet 1
    current_elev = base_elev
    hnsz_dict = {}
    hnsz_list = []

    for block in layer_blocks:
        # Determine this layer's base elevation (= top of previous layer or base_elev)
        layer_base = current_elev
        top_elev = block.get('top_elev', layer_base)
        thicknesses = block.get('thicknesses', [])
        n_sub = block.get('n_sublayers', len(thicknesses))
        name = block.get('name', '')

        # Actual sublayer thicknesses: 'proportional sublayering' in HGS uses the values
        # as fractions of the total layer thickness when their sum != total layer thickness,
        # or as absolute values when their sum equals the layer thickness.
        layer_thickness = top_elev - layer_base
        sum_props = sum(thicknesses)
        if abs(sum_props - layer_thickness) < 1e-9:
            # Values are already absolute thicknesses
            abs_thicknesses = thicknesses
        else:
            # Values are proportions; scale to actual thickness
            abs_thicknesses = [t / sum_props * layer_thickness for t in thicknesses]
        # HGS 'proportional sublayering' lists thicknesses from TOP to BOTTOM of the
        # layer (shallowest sublayer first).  Node sheets are numbered from the model
        # base upward, so reverse the list before accumulating elevations bottom-up.
        abs_thicknesses = list(reversed(abs_thicknesses))

        # Node sheets for this layer: sheet_number is already the bottom sheet
        if name == coupled_layer_name.lower():
            # Record bottom boundary sheet (shared with layer below or base)
            hnsz_dict[sheet_number] = layer_base
            hnsz_list.append(layer_base)
            z = layer_base
            for dz in abs_thicknesses:
                z += dz
                sheet_number += 1
                hnsz_dict[sheet_number] = round(z, 10)
                hnsz_list.append(round(z, 10))
            current_elev = z
        else:
            # Not the coupled layer — just advance sheet counter and elevation
            z = layer_base
            for dz in abs_thicknesses:
                z += dz
                sheet_number += 1
            current_elev = z

    return hnsz_dict, hnsz_list


def DevelopVerticalNodeSpacing(node_sheet_elevations):
    """Build a hnsz_dict from a plain list of z-elevations (manual alternative to
    ParseGrokLayerElevations when a grok file is not available).

    Parameters:
    node_sheet_elevations (list): z-elevations [m] for each node sheet of the coupled
        layer ordered from the bottom sheet to the top sheet.

    Returns:
    hnsz_dict (dict): maps HGS node sheet number (1-based from model bottom) to
        z-elevation in metres.  Sheet numbering starts at 1.
    """
    hnsz_dict = {}
    for i, z in enumerate(node_sheet_elevations):
        hnsz_dict[i + 1] = float(z)
    return hnsz_dict
    
def DevelopHorizontalMapping(all_cv_shapefile_path,coupled_mod_mapping_dir):
    """Develop dictionaries and shapefiles defining the horizontal mapping of HGS areas onto individual DSSAT models

    Parameters:
    all_cv_shapefile_path (str): path to shapefile of HGS nodal control volumes
    coupled_mod_mapping_dir (str): 

    Returns:
    hncvdm_dict (dict): dictionary defining horizontal mapping of HGS node numbers (CV #'s) to DSSAT models
    dm_area_shp_dict (dict): dictionary detailing area and shapefile path for each DSSAT model's associated nodal control volume
    
    
    """
    from .CouplingModes import is_blank_id
    # Load cv shapefile
    all_cv = gpd.read_file(all_cv_shapefile_path)
    # Develop horizontal dictionary that maps HGS node cv numbers to DSSAT models and includes area information.
    # A blank dssat_id marks an UNCOUPLED node (partial coupling): it stays in
    # hncvdm (the dict must hold ALL 2-D nodes — len(hncvdm) is the per-sheet
    # node count used for global node numbering) with dssat_id None.
    hncvdm_dict = {}
    for entry in all_cv['node_id'].values:
        dssat_id = all_cv.loc[all_cv['node_id'] == entry,'dssat_id'].values[0]
        if is_blank_id(dssat_id):
            dssat_id = None
        hncvdm_dict[entry] = [dssat_id,all_cv.loc[all_cv['node_id'] == entry,'area'].values[0]]
    # Create individual shapefiles of the area of nodal control volumes used for each dssat model and store areas and shapefile paths in a dictionary
    dm_area_shp_dict = {}
    for id_val in all_cv['dssat_id'].unique():
        if is_blank_id(id_val):
            continue
        cv = all_cv.loc[all_cv['dssat_id'] == id_val,:]
        cv = cv.dissolve(by = 'dssat_id', aggfunc = {'node_id':'first',
                                                     'area':'sum'})
        cv_shapefile_path = os.path.join(coupled_mod_mapping_dir,'cv_dssatmod_{}.shp'.format(id_val))
        dm_area_shp_dict[id_val] = [cv['area'].values[0],cv_shapefile_path]
        cv.to_file(cv_shapefile_path)
    return hncvdm_dict,dm_area_shp_dict

def GenerateMappingPickle(coupled_model_mapping_dir,dlhl_dict,hldl_dict,hnsdb_dict,dlhnsud_dict,hncvdm_dict,dm_area_shp_dict,hnsz_dict=None,grok_file_path=None,coupled_layer_name=None,node_modes=None):
    """Bundle all mapping outputs and pickle them in mapping directory for model controller to use.

    Vertical node-sheet elevations (hnsz) are required to correct the half-element offset
    between HGS CV face flux positions and DSSAT layer boundary positions in
    GenerateDSSATDailyDRNHGSVWCDiff.  They can be supplied in two ways:

    1. Pass hnsz_dict directly (output of DevelopVerticalNodeSpacing or ParseGrokLayerElevations).
    2. Pass grok_file_path + coupled_layer_name so the function parses the grok file
       automatically via ParseGrokLayerElevations.  Option 1 takes precedence if both given.

    Parameters:
    dlhl_dict (dict): maps DSSAT layers to HGS layers
    hldl_dict (dict): maps HGS layers to DSSAT layers
    hnsdb_dict (dict): maps HGS node sheets to DSSAT borders
    dlhnsud_dict (dict): maps DSSAT layers to HGS up and down node sheets
    hncvdm_dict (dict): dictionary defining horizontal mapping of HGS node numbers (CV #'s) to DSSAT models
    dm_area_shp_dict (dict): dictionary detailing area and shapefile path for each DSSAT model's associated nodal control volume
    hnsz_dict (dict, optional): maps HGS node sheet numbers to z-elevations in metres
        (output of DevelopVerticalNodeSpacing or ParseGrokLayerElevations).
    grok_file_path (str, optional): absolute path to the HGS .grok template file.
        Used together with coupled_layer_name to auto-parse hnsz when hnsz_dict is None.
    coupled_layer_name (str, optional): name of the coupled layer in the grok file, e.g. 'Coup'.
    node_modes (dict, optional): per-node coupling modes (CouplingModes.LoadNodeModes output).
        Stored as mapping['node_modes'] for the controller; None = legacy (all nodes coupled).

    Returns:

    """
    # Pickle Path
    pickle_path = os.path.join(coupled_model_mapping_dir,'mapping_pkl.p')
    # Create dictionary
    mapping = {}
    mapping['dlhl'] = dlhl_dict
    mapping['hldl'] = hldl_dict
    mapping['hnsdb'] = hnsdb_dict
    mapping['dlhnsud'] = dlhnsud_dict
    mapping['hncvdm'] = hncvdm_dict
    mapping['dm_area_shp'] = dm_area_shp_dict
    if node_modes is not None:
        mapping['node_modes'] = dict(node_modes)
    # Resolve vertical node-sheet elevations
    if hnsz_dict is not None:
        mapping['hnsz'] = hnsz_dict
    elif grok_file_path is not None and coupled_layer_name is not None:
        parsed_hnsz, _ = ParseGrokLayerElevations(grok_file_path, coupled_layer_name)
        mapping['hnsz'] = parsed_hnsz
    with open(pickle_path,'wb') as file:
        pkl.dump(mapping,file)