'''
Copyright (c) 2025 Cameron S. Bodine
'''

#########
# Imports
import os, sys
import glob
import inspect
import re
import faulthandler
import tempfile
import time
import psutil
from osgeo import gdal, ogr, osr
import rasterio as rio
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.transform import from_origin
from rasterio.enums import ColorInterp
import rasterio.features as rio_features
from affine import Affine as rio_Affine
import geopandas as gpd
import pandas as pd
import shapely
import numpy as np
from skimage.transform import resize, warp, PiecewiseAffineTransform
from skimage.morphology import remove_small_objects, remove_small_holes
from skimage.measure import label as sklabel
from skimage.segmentation import watershed
from joblib import Parallel, delayed
from tqdm import tqdm
from shapely.geometry import box, shape
from PIL import ImageColor, Image
import cv2
import json
import warnings
import shutil
from shapely.wkt import loads

from skimage.io import imsave, imread
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

_SHAPEFILE_CACHE_PATH = None
_SHAPEFILE_CACHE = None
_RASTER_CACHE_PATH = None
_RASTER_CACHE = None
_CLASS_METADATA_CACHE = {}
_FOOTPRINT_CACHE = {}
_MOVING_WINDOW_CACHE = {}
_FAULT_LOG_FILE = None
_FAULT_LOG_DIR = os.path.join(tempfile.gettempdir(), 'pingtile_crash_logs')


def _enable_worker_fault_logging():
    """Enable faulthandler once per process so segfaults leave a per-PID traceback file."""
    global _FAULT_LOG_FILE

    if _FAULT_LOG_FILE is not None:
        return

    os.makedirs(_FAULT_LOG_DIR, exist_ok=True)
    log_path = os.path.join(_FAULT_LOG_DIR, f'fault_{os.getpid()}.log')
    _FAULT_LOG_FILE = open(log_path, 'w')
    faulthandler.enable(file=_FAULT_LOG_FILE, all_threads=True)

    # cv2's internal thread pool competes with joblib's process-level parallelism.
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass


def _log_worker_memory(i: int, tag: str = ''):
    """Print this worker's RSS to stderr so growth can be correlated with a window index before a crash."""
    try:
        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
        avail_mb = psutil.virtual_memory().available / (1024 ** 2)
        print(
            f'[mem] pid={os.getpid()} win={i} {tag} rss_mb={rss_mb:.1f} sys_avail_mb={avail_mb:.1f}',
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        pass


def _get_cached_shapefile(shp: str):
    """Load one shapefile per worker instead of reopening it for every window."""
    global _SHAPEFILE_CACHE_PATH, _SHAPEFILE_CACHE

    if _SHAPEFILE_CACHE_PATH != shp:
        _SHAPEFILE_CACHE = gpd.read_file(shp)
        _SHAPEFILE_CACHE_PATH = shp

    return _SHAPEFILE_CACHE


def _get_cached_raster(mosaic: str):
    """Keep one read-only raster handle per worker and mosaic path."""
    global _RASTER_CACHE_PATH, _RASTER_CACHE

    if _RASTER_CACHE_PATH != mosaic:
        if _RASTER_CACHE is not None:
            _RASTER_CACHE.close()
        _RASTER_CACHE = rio.open(mosaic)
        _RASTER_CACHE_PATH = mosaic

    return _RASTER_CACHE


def _get_class_metadata(class_crosswalk: dict):
    key = tuple(sorted((str(name), str(value)) for name, value in class_crosswalk.items()))
    if key not in _CLASS_METADATA_CACHE:
        mask_like_values = set()
        valid_class_values = set()
        value_to_class_name = {}
        value_to_name = {}
        for name, value in class_crosswalk.items():
            if not _is_int_like(value):
                continue
            value = int(value)
            name_text = str(name)
            name_lower = name_text.strip().lower()
            value_to_class_name[value] = name_text
            value_to_name[value] = name_lower
            if name_lower in ('mask', 'shadow'):
                mask_like_values.add(value)
            elif value > 0:
                valid_class_values.add(value)
        _CLASS_METADATA_CACHE[key] = (
            mask_like_values,
            valid_class_values,
            value_to_class_name,
            value_to_name,
        )
    return _CLASS_METADATA_CACHE[key]


#========================================================
def _configure_gdal_runtime():
    """Set predictable GDAL behavior and locate GDAL data files when possible."""

    # Keep backward-compatible behavior for current code paths.
    gdal.DontUseExceptions()

    if os.environ.get('GDAL_DATA'):
        return

    conda_prefix = os.environ.get('CONDA_PREFIX', '')
    candidates = [
        os.path.join(os.path.dirname(gdal.__file__), 'data', 'gdal'),
        os.path.join(os.path.dirname(gdal.__file__), 'gdal-data'),
        os.path.join(sys.prefix, 'Library', 'share', 'gdal'),
        os.path.join(sys.prefix, 'share', 'gdal'),
        os.path.join(conda_prefix, 'Library', 'share', 'gdal') if conda_prefix else '',
        os.path.join(conda_prefix, 'share', 'gdal') if conda_prefix else '',
    ]

    for path in candidates:
        if path and os.path.isdir(path):
            os.environ['GDAL_DATA'] = path
            break


_configure_gdal_runtime()

_REMOVE_SMALL_OBJECTS_PARAMS = inspect.signature(remove_small_objects).parameters
_REMOVE_SMALL_HOLES_PARAMS = inspect.signature(remove_small_holes).parameters


def _remove_small_objects_compat(ar, min_size, **kwargs):
    """Call skimage.remove_small_objects across API versions without changing semantics."""

    if 'max_size' in _REMOVE_SMALL_OBJECTS_PARAMS:
        max_size = max(int(min_size) - 1, 0)
        return remove_small_objects(ar, max_size=max_size, **kwargs)

    return remove_small_objects(ar, min_size=min_size, **kwargs)


def _remove_small_holes_compat(ar, area_threshold, **kwargs):
    """Call skimage.remove_small_holes across API versions without changing semantics."""

    if 'max_size' in _REMOVE_SMALL_HOLES_PARAMS:
        max_size = max(int(area_threshold) - 1, 0)
        return remove_small_holes(ar, max_size=max_size, **kwargs)

    return remove_small_holes(ar, area_threshold=area_threshold, **kwargs)


def _is_int_like(value) -> bool:
    """Return True when the value can be interpreted as an integer."""

    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False


def build_case_insensitive_basename_lookup(map_files: list[str]) -> dict:
    """Build a basename lookup that matches names regardless of case and common suffixes.

    Mosaic indexes are preserved intentionally because names like "mosaic_0" and
    "mosaic_12" are distinct data products and must not collapse to the same key.
    """

    lookup = {}
    duplicate_names = set()
    suffixes = ('_reproj', '_map', '_shp', '_tif', '_tiff', '_polygon', '_polygons')
    _pingmapper_prefix_re = re.compile(r'(_rect_wcr|_wcr)(?=_mosaic(?:_\d+)?$)', re.IGNORECASE)
    # Matches a trailing _N index (e.g. transect_1) but not embedded tokens like rec00004.
    _trailing_index_re = re.compile(r'_\d+$')
    # Matches standalone 6-8 digit date tokens (e.g. _20260430_ or _2026430_).
    _date_token_re = re.compile(r'_\d{6,8}(?=_|$)')

    def _normalize_name(name: str) -> str:
        normalized = name.strip().lower()
        normalized = _pingmapper_prefix_re.sub('', normalized)
        for suffix in suffixes:
            if normalized.endswith(suffix):
                normalized = normalized[:-len(suffix)]
                break
        return normalized

    for map_file in map_files:
        base = os.path.splitext(os.path.basename(map_file))[0]
        key_exact = _normalize_name(base)

        if key_exact not in lookup:
            lookup[key_exact] = map_file
        else:
            duplicate_names.add(base)

        # Fallback keys are only useful when a basename is not an indexed mosaic.
        if '_mosaic_' not in key_exact:
            key_no_index = _trailing_index_re.sub('', key_exact)
            key_no_date = _date_token_re.sub('', key_exact)
            if key_no_index not in lookup:
                lookup[key_no_index] = map_file
            if key_no_date not in lookup and key_no_date != key_exact:
                lookup[key_no_date] = map_file

    return lookup


def _safe_intersection(gdf: gpd.GeoDataFrame, window_geom) -> gpd.GeoDataFrame:
    """Clip each feature individually and drop any malformed geometry that triggers GEOS topology errors."""

    safe_rows = []
    for idx, geom in gdf.geometry.items():
        try:
            clipped = geom.intersection(window_geom)
        except Exception:
            continue

        if clipped is None or clipped.is_empty:
            continue

        safe_rows.append((idx, clipped))

    if not safe_rows:
        return gdf.iloc[0:0].copy()

    result = gdf.loc[[idx for idx, _ in safe_rows]].copy()
    result['geometry'] = [geom for _, geom in safe_rows]
    return result


def _get_class_name_map(config: dict) -> dict:
    """Build a class-id to class-name mapping from legacy or Hugging Face configs."""

    class_names = config.get('MY_CLASS_NAMES')
    if isinstance(class_names, dict) and class_names:
        return {str(int(key)): str(value) for key, value in class_names.items() if _is_int_like(key)}

    raw_id2label = config.get('id2label')
    if isinstance(raw_id2label, dict) and raw_id2label:
        if all(_is_int_like(key) for key in raw_id2label) and all(isinstance(value, str) for value in raw_id2label.values()):
            return {str(int(key)): value for key, value in raw_id2label.items()}
        if all(isinstance(key, str) for key in raw_id2label) and all(_is_int_like(value) for value in raw_id2label.values()):
            return {str(int(value)): key for key, value in raw_id2label.items()}

    raw_label2id = config.get('label2id')
    if isinstance(raw_label2id, dict) and raw_label2id:
        if all(isinstance(key, str) for key in raw_label2id) and all(_is_int_like(value) for value in raw_label2id.values()):
            return {str(int(value)): key for key, value in raw_label2id.items()}
        if all(_is_int_like(key) for key in raw_label2id) and all(isinstance(value, str) for value in raw_label2id.values()):
            return {str(int(key)): value for key, value in raw_label2id.items()}

    raise ValueError('Could not derive class names from config file. Expected MY_CLASS_NAMES, id2label, or label2id.')

#========================================================
# def reproject_raster(src_path: str, 
#                      dst_path: str, 
#                      dst_crs: str):

#     file_name = os.path.basename(src_path)
#     file_type = file_name.split('.')[-1]
#     out_file = file_name.replace('.'+file_type, '_reproj.tif')
#     dst_path = os.path.join(dst_path, out_file)

#     if os.path.exists(dst_path):
#         try:
#             os.remove(dst_path)
#         except:
#             pass
    
#     cell_size = 0.05

#     dst_tmp = dst_path.replace('.tif', '_tmp.tif')

#     with rio.open(src_path) as src:
#         transform, width, height = calculate_default_transform(
#             src.crs, dst_crs, src.width, src.height, *src.bounds)
#         kwargs = src.meta.copy()
#         kwargs.update({
#             'crs': dst_crs,
#             'transform': transform,
#             'width': width,
#             'height': height,
#             'count': 1,  # Ensure single band
#             'dtype': 'uint8'  # Greyscale
#         })

#         src_crs = int(str(src.crs).split(':')[-1])

#         if src_crs == dst_crs:
#             return src_path

#         with rio.open(dst_tmp, 'w', **kwargs) as dst:
#             reproject(
#                 source = rio.band(src, 1),
#                 destination=rio.band(dst, 1),
#                 src_transform=src.transform,
#                 src_crs=src.crs,
#                 dst_transform=transform,
#                 dst_crs=dst_crs,
#                 resampling=Resampling.nearest if src_path.endswith('.png') else Resampling.bilinear,
#                 dst_nodata=src.nodata
#             )

#     t = gdal.Warp(dst_path, dst_tmp, xRes = cell_size, yRes = cell_size, targetAlignedPixels=True)

#     t = None

#     os.remove(dst_tmp)

#     return dst_path

def _compute_out_shape(dst_bounds, cell_size, max_pixels):
    left, bottom, right, top = dst_bounds
    width = max(1, int(round((right - left) / cell_size)))
    height = max(1, int(round((top - bottom) / cell_size)))
    est = width * height
    if est > max_pixels:
        scale = (est / max_pixels) ** 0.5
        width = max(1, int(width / scale))
        height = max(1, int(height / scale))
    return width, height



_GDAL_CACHE_MB = 2048


def _gdal_threads(num_threads) -> int:
    """
    Resolve a ``threadCnt``-style value to a positive thread count, using the
    same rules as ``mapper_workflow.resolve_thread_count``: 0 = all CPUs,
    negative = all CPUs minus |n|, (0, 1) = proportion of CPUs, otherwise
    the integer value, capped at the CPU count.
    """
    n_cpu = os.cpu_count() or 1
    if num_threads is None or num_threads == 0:
        n = n_cpu
    elif num_threads < 0:
        n = n_cpu + int(num_threads)
    elif num_threads < 1:
        n = int(n_cpu * num_threads)
    else:
        n = int(num_threads)
    return max(1, min(n, n_cpu))


def reproject_raster_gray(src_path: str, 
                     dst_path: str, 
                     dst_crs: str,
                     num_threads: int = 1):
    """Copy matching-CRS rasters or reproject grayscale rasters to ``*_rproj.tif``."""

    base = os.path.splitext(os.path.basename(src_path))[0]
    out_path = os.path.join(dst_path, f"{base}_rproj.tif")
    os.makedirs(dst_path, exist_ok=True)

    if os.path.exists(out_path) and os.path.abspath(out_path) != os.path.abspath(src_path):
        os.remove(out_path)
    
    cell_size = 0.05

    with rio.open(src_path) as src:
        dst_crs_obj = rio.crs.CRS.from_user_input(dst_crs)
        if src.crs == dst_crs_obj:
            print(
                f"Raster CRS matches {dst_crs_obj}; copying {os.path.basename(src_path)} "
                f"to {os.path.basename(out_path)}."
            )
            if os.path.abspath(out_path) != os.path.abspath(src_path):
                shutil.copy2(src_path, out_path)
            return out_path, False

        print(
            f"Raster CRS {src.crs} differs from {dst_crs_obj}; reprojecting "
            f"{os.path.basename(src_path)} to {os.path.basename(out_path)}."
        )
        nodata = src.nodata

    n_threads = _gdal_threads(num_threads)
    resample_alg = 'near' if src_path.endswith('.png') else 'bilinear'
    warp_opts = gdal.WarpOptions(
        format='GTiff',
        srcBands=[1],
        dstSRS=dst_crs_obj.to_wkt(),
        xRes=cell_size,
        yRes=cell_size,
        targetAlignedPixels=True,
        resampleAlg=resample_alg,
        outputType=gdal.GDT_Byte,
        dstNodata=nodata,
        warpOptions=[f'NUM_THREADS={n_threads}'],
        warpMemoryLimit=512,
        creationOptions=[
            'TILED=YES', 'COMPRESS=LZW', 'PREDICTOR=2',
            f'NUM_THREADS={n_threads}',
        ],
    )
    with rio.Env(GDAL_CACHEMAX=_GDAL_CACHE_MB, GDAL_NUM_THREADS=n_threads):
        ds = gdal.Warp(out_path, src_path, options=warp_opts)
    if ds is None:
        raise RuntimeError(f"gdal.Warp failed for {src_path}")
    ds = None

    return out_path, True




def reproject_raster_keep_bands(
        src_path: str,
        dst_dir: str,
        dst_crs: str | int,
        cell_size: float | None = None,
        max_pixels: int = 250_000_000,
        overwrite: bool = True,
        resampling: Resampling = Resampling.bilinear,
        num_threads: int = 1,):
    """
    Copy matching-CRS rasters or reproject while preserving all bands and dtype.
    Output is written as ``*_rproj.tif``.
    If cell_size provided, resample to that pixel size (dst CRS units).
    """
    if isinstance(dst_crs, int):
        dst_crs_str = f"EPSG:{dst_crs}"
    else:
        dst_crs_str = dst_crs

    base = os.path.splitext(os.path.basename(src_path))[0]
    out_path = os.path.join(dst_dir, f"{base}_rproj.tif")
    if os.path.exists(out_path) and os.path.abspath(out_path) != os.path.abspath(src_path):
        os.remove(out_path)
    os.makedirs(dst_dir, exist_ok=True)

    with rio.open(src_path) as src:
        src_crs = src.crs
        dst_crs_obj = rio.crs.CRS.from_string(dst_crs_str)
        same_crs = (src_crs == dst_crs_obj)

        if same_crs and cell_size is None:
            print(
                f"Raster CRS matches {dst_crs_obj}; copying {os.path.basename(src_path)} "
                f"to {os.path.basename(out_path)}."
            )
            if os.path.abspath(out_path) != os.path.abspath(src_path):
                shutil.copy2(src_path, out_path)
            return out_path, False

        method = "reprojecting" if not same_crs else "resampling"
        print(
            f"Raster CRS {src_crs} {'differs from' if not same_crs else 'matches'} "
            f"{dst_crs_obj}; {method} {os.path.basename(src_path)} to "
            f"{os.path.basename(out_path)}."
        )
        dst_bounds = rio.warp.transform_bounds(src_crs, dst_crs_obj, *src.bounds)

        if cell_size is None:
            transform, width, height = calculate_default_transform(
                src_crs, dst_crs_obj, src.width, src.height, *src.bounds)
        else:
            width, height = _compute_out_shape(dst_bounds, cell_size, max_pixels)
            transform = rio.transform.from_origin(
                dst_bounds[0], dst_bounds[3],
                (dst_bounds[2]-dst_bounds[0]) / width,
                (dst_bounds[3]-dst_bounds[1]) / height
            )

        profile = src.profile.copy()
        # Drop any block size carried over from the source profile (e.g. strip-encoded
        # rasters use blockxsize == width), since it may not be a multiple of 16 for the
        # new (reprojected) dimensions and would otherwise cause a RasterBlockError.
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update({
            "crs": dst_crs_obj,
            "transform": transform,
            "width": width,
            "height": height,
            "compress": "LZW",
            "predictor": 2 if np.dtype(profile["dtype"]).kind in "ui" else 3,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256
        })

    with rio.open(src_path) as src:
        # Reprojecting an alpha/mask band with bilinear resampling smears its
        # hard 0/255 edge into soft intermediate values, letting the mosaic's
        # true data boundary bleed outward once thresholded. Resample it with
        # nearest-neighbor to keep the edge crisp, and preserve band roles
        # (colorinterp) so downstream code can find the alpha band reliably.
        has_alpha = src.count >= 2 and src.colorinterp[-1] == ColorInterp.alpha

        n_threads = _gdal_threads(num_threads)
        with rio.Env(GDAL_CACHEMAX=_GDAL_CACHE_MB,
                     GDAL_NUM_THREADS=n_threads), \
                rio.open(out_path, "w", **profile) as dst:
            for b in range(1, src.count + 1):
                is_alpha_band = has_alpha and b == src.count
                reproject(
                    source=rio.band(src, b),
                    destination=rio.band(dst, b),
                    src_transform=src.transform,
                    src_crs=src_crs,
                    dst_transform=transform,
                    dst_crs=dst_crs_obj,
                    resampling=Resampling.nearest if is_alpha_band else resampling,
                    dst_nodata=src.nodata,
                    num_threads=n_threads,
                    warp_mem_limit=512,
                )

            if src.nodata is not None:
                dst.nodata = src.nodata

            dst.colorinterp = src.colorinterp

    return out_path, True

#========================================================


#========================================================
def reproject_shp(src_path: str, 
                  dst_crs: str,
                  ):
    '''
    Rproject shapefile to dst_crs and save to new shapefile.
    '''

    out_file = src_path.replace('.shp', '_reproj.shp')

    # Remove the previous shapefile and every sidecar so the output is rebuilt.
    out_stem = os.path.splitext(out_file)[0]
    for existing_file in glob.glob(f'{out_stem}.*'):
        os.remove(existing_file)

    gdf = gpd.read_file(src_path)

    gdf = gdf.to_crs(epsg=int(dst_crs))

    # # Reclassify based on classCrossWalk
    # outClassName = '_reclass_'

    # gdf[outClassName] = gdf[classFieldName].map(classCrossWalk).fillna(0).astype(int)

    gdf.to_file(out_file, driver='ESRI Shapefile')

    return out_file

#========================================================
def getMovingWindow_rast(sonRast: str,
                         windowSize: tuple,
                         windowStride_m: float):

    cache_key = (sonRast, tuple(windowSize), windowStride_m)
    cached = _MOVING_WINDOW_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    # Open the raster
    with rio.open(sonRast) as sonRast:

        # compute window size in pixels (round to nearest)
        windowSize_px = (
            int(round(windowSize[0] / sonRast.res[0])),
            int(round(windowSize[1] / sonRast.res[1])),
        )

        # compute stride in pixels (no mysterious /2). Ensure at least 1 px.
        windowStride_px = max(1, int(round(windowStride_m / sonRast.res[0])))

        movWindow = []

        # iterate windows but ensure the window stays inside raster bounds
        # use last-start positions so we include the right/bottom edge when not divisible
        # x_starts = list(range(0, sonRast.width + 1, windowStride_px))
        # y_starts = list(range(0, sonRast.height + 1, windowStride_px))
        x_starts = list(range(0, sonRast.width + windowSize_px[0] + 1, windowStride_px))
        y_starts = list(range(0, sonRast.height + windowSize_px[1] + 1, windowStride_px))

        # # if there is leftover remainder, include the last window anchored at the edge
        # if (sonRast.width - windowSize_px[0]) not in x_starts:
        #     x_starts.append(sonRast.width - windowSize_px[0])
        # if (sonRast.height - windowSize_px[1]) not in y_starts:
        #     y_starts.append(sonRast.height - windowSize_px[1])

        for i in x_starts:
            for j in y_starts:
                window = rio.windows.Window(i, j, windowSize_px[0], windowSize_px[1])
                # pass the dataset transform (not the window transform)
                window_extent = rio.windows.bounds(window, transform=sonRast.transform)
                movWindow.append(window_extent)

    # Convert movWindow into a gdf
    # Convert movWindow into a list of geometries
    geometries = [shapely.geometry.box(extent[0], extent[1], extent[2], extent[3]) for extent in movWindow]

    # Create a GeoDataFrame
    gdf = gpd.GeoDataFrame(geometry=geometries, crs=sonRast.crs)

    _MOVING_WINDOW_CACHE[cache_key] = gdf.copy()

    return gdf

#========================================================
def getMovingWindow(df: pd.DataFrame,
                         windowSize: tuple,
                         windowStride_m: int,
                         epsg: int = 4326):

    '''
    '''

    min_x = df['x_min'].min()
    max_x = df['x_max'].max()
    min_y = df['y_min'].min()
    max_y = df['y_max'].max()

    movWindow = []

    x = min_x
    # while x + windowSize[0] <= max_x:
    while x <= max_x:
        y = min_y
        # while y + windowSize[1] <= max_y:
        while y <= max_y:
            extent = (x, y, x + windowSize[0], y + windowSize[1])
            movWindow.append(extent)
            y += windowStride_m
        x += windowStride_m    

    # Convert movWindow into a gdf
    # Convert movWindow into a list of geometries
    geometries = [shapely.geometry.box(extent[0], extent[1], extent[2], extent[3]) for extent in movWindow]

    # Create a GeoDataFrame
    gdf = gpd.GeoDataFrame(geometry=geometries, crs=f'epsg:{epsg}')

    return gdf

#========================================================
def getMaskFootprint(sonPath: str,
                     pix_res: float=10.0,
                     buffer_m: float=100.0):

    cache_key = (sonPath, pix_res, buffer_m)
    if cache_key in _FOOTPRINT_CACHE:
        return _FOOTPRINT_CACHE[cache_key]

    # # Open the mask file
    # with rio.open(maskPath) as src:

    #     # Resize for faster processing if large

    # Get filname
    fileName = os.path.basename(sonPath)
    f_out = sonPath.replace('.tif', '_footprint.tif')
    footprint_gdf = None

    # Get output path
    outDir = os.path.dirname(sonPath)
    # Resize with gdal
    t = gdal.Warp(f_out, sonPath, xRes = pix_res, yRes = pix_res, targetAlignedPixels=True)
    t = None

    # Read resized raster
    with rio.open(f_out) as src:
        # Prefer the alpha band's own pixel values when present; GDAL/rasterio
        # can silently let a dataset's nodata attribute shadow the alpha band
        # (NodataShadowWarning), so checking band 1 alone (or nodata) can
        # mismark real data as invalid or leave true edge padding unmasked.
        has_alpha = src.count >= 2 and src.colorinterp[-1] == ColorInterp.alpha
        if has_alpha:
            data = src.read(src.count)
            valid_mask = data != 0
        else:
            data = src.read(1)
            # Create mask of valid (non-nodata) pixels
            if src.nodata is not None:
                valid_mask = data != src.nodata
            else:
                # If no nodata value, assume 0 or NaN are invalid
                valid_mask = (data != 0) & ~np.isnan(data)

        # Set valid pixels to 1, others to 0
        valid_mask = valid_mask.astype('uint8')

        # Extract shapes (polygons) from valid data regions
        shapes_gen = rio.features.shapes(valid_mask.astype('uint8'), mask=valid_mask, transform=src.transform)

        # Collect all valid data polygons
        geoms = [shape(geom) for geom, val in shapes_gen if val == 1]

        if geoms:
            # Combine all valid data polygons into one geometry
            from shapely.ops import unary_union
            data_footprint = unary_union(geoms)

            # Create GeoDataFrame correctly - pass dict with column name
            footprint_gdf = gpd.GeoDataFrame({'id': [1]}, geometry=[data_footprint], crs=src.crs)

            # Apply a buffer of 10 meters to the footprint to ensure coverage
            footprint_gdf['geometry'] = footprint_gdf.geometry.buffer(buffer_m)

            # # Save the footprint GeoDataFrame to a file
            # footprint_shp = os.path.join(outDir, fileName.replace('.tif', '_footprint.shp'))
            # footprint_gdf.to_file(footprint_shp)

    if os.path.exists(f_out):
        os.remove(f_out)

    if footprint_gdf is not None and not footprint_gdf.empty:
        _FOOTPRINT_CACHE[cache_key] = footprint_gdf.geometry.iloc[0]
        return _FOOTPRINT_CACHE[cache_key]

    _FOOTPRINT_CACHE[cache_key] = None
    return None


#========================================================
def doMovWin_imgshp(i: int,
                 movWin: gpd.GeoDataFrame,
                 mosaic: str,
                 shp: str,
                 target_size: list,
                 outSonDir: str,
                 outMaskDir: str,
                 outPltDir: str,
                 outName: str,
                 classFieldName: str,
                 minArea_percent: float,
                 windowSize: tuple,
                 classCrossWalk: dict={},
                 doPlot: bool=False,
                 allowNoMapTiles: bool=False,
                 grayscale: bool=False
                 ):

    def _skip(reason: str):
        return {'status': 'skipped', 'reason': reason}

    _enable_worker_fault_logging()

    minArea = minArea_percent * windowSize[0]*windowSize[1]
    mask_like_values, valid_class_values, value_to_class_name, value_to_name = _get_class_metadata(classCrossWalk)
    
    mosaicName = os.path.basename(mosaic)
    if mosaicName.endswith(('_reproj.tif', '_rproj.tif')):
        mosaicName = mosaicName.rsplit('_', 1)[0]

    # Open the raster
    sonRast = _get_cached_raster(mosaic)

    # Iterate each window
    # for i, movWin in movWin.iterrows():
    # print(f"{i} of {total_win}")
    # Get the geometry of the window
    window_geom = movWin.geometry if hasattr(movWin, 'geometry') else movWin

    # Get the bounds
    window_bounds = window_geom.bounds

    win_coords = ''
    for b in window_bounds:
        b = int(round(b, 0))

        win_coords += str(b)+'_'

    win_coords = win_coords[:-1]

    try:
        hmDF = _get_cached_shapefile(shp)

        # Clip candidate habitat features directly; overlay creates a large
        # temporary GeoDataFrame for every window and retains allocator memory.
        candidate_idx = hmDF.sindex.query(window_geom, predicate='intersects')
        clipped_hmDF = hmDF.iloc[candidate_idx].copy()
        if not clipped_hmDF.empty:
            clipped_hmDF = _safe_intersection(clipped_hmDF, window_geom)
    except Exception:
        raise


    # Calculate the area of the clipped habitat map
    clipped_hmDF['area'] = clipped_hmDF.geometry.area

    totalArea = clipped_hmDF['area'].sum()
    export_empty_label = False
    class_areas = {}

    if totalArea > 0:

        # Calculate cross walk class. Try direct mapping first, then normalized string keys.
        mapped_values = clipped_hmDF[classFieldName].map(classCrossWalk)
        if mapped_values.isna().any():
            normalized_crosswalk = {
                str(k).strip().lower(): int(v)
                for k, v in classCrossWalk.items()
                if _is_int_like(v)
            }
            normalized_src = clipped_hmDF[classFieldName].astype(str).str.strip().str.lower()
            mapped_values = mapped_values.where(mapped_values.notna(), normalized_src.map(normalized_crosswalk))

        clipped_hmDF['value'] = pd.to_numeric(mapped_values, errors='coerce')

        # Only valid habitat classes count toward minArea_percent.
        # Ignore mask/shadow when deciding whether to export the tile.
        # Explicitly drop mask-only windows.
        if mask_like_values:
            mask_area = clipped_hmDF.loc[
                clipped_hmDF['value'].isin(mask_like_values),
                'area'
            ].sum()
            if np.isclose(mask_area, totalArea):
                return _skip('mask_only')

        valid_area = 0.0
        if valid_class_values:
            valid_area = clipped_hmDF.loc[
                clipped_hmDF['value'].isin(valid_class_values),
                'area'
            ].sum()

        # If there is no mapped class coverage at all, optionally export as class 0.
        if valid_area <= 0:
            if not allowNoMapTiles:
                return _skip('no_class_allow_disabled')
            export_empty_label = True
        elif valid_area < minArea:
            return _skip('classified_below_min_area')

        if not export_empty_label:
            # Calculate the total area for each class
            class_areas = clipped_hmDF.groupby(classFieldName)['area'].sum()
            class_areas /= totalArea

            class_areas = class_areas.to_dict()
    elif not allowNoMapTiles:
        return _skip('no_map_overlap_allow_disabled')
    else:
        export_empty_label = True

    # Clip the raster using the window geometry
    try:
        raster_bounds = box(*sonRast.bounds)
        if not raster_bounds.intersects(window_geom):
            return _skip('outside_raster')  # window is completely outside the raster; skip it

        raster_window = rio.windows.from_bounds(
            *window_geom.bounds,
            transform=sonRast.transform,
        )
        clipped_raster_orig = sonRast.read(window=raster_window, masked=True)
        clipped_transform = sonRast.window_transform(raster_window)

        # Handle band count: limit to 3 if >= 3, keep as 1 if 1
        num_bands = clipped_raster_orig.shape[0]

        if num_bands == 1:
            # Single band: shape is (1, height, width) -> (height, width)
            band = clipped_raster_orig[0]
            valid_data_mask = ~np.ma.getmaskarray(band)
            clipped_raster_2d = np.where(valid_data_mask, np.ma.getdata(band), 0).astype('float32', copy=False)
        elif num_bands >= 3:
            # Three or more bands: take first 3 bands
            clipped_raster_2d = []
            for b in range(3):
                band = clipped_raster_orig[b]
                band_mask = ~np.ma.getmaskarray(band)
                clipped_raster_2d.append(np.where(band_mask, np.ma.getdata(band), 0).astype('float32', copy=False))
            clipped_raster_2d = np.asarray(clipped_raster_2d, dtype='float32')
            valid_data_mask = ~np.ma.getmaskarray(clipped_raster_orig[0])
            num_bands = 3
        else:
            # 2 bands: keep as is
            clipped_raster_2d = []
            for b in range(2):
                band = clipped_raster_orig[b]
                band_mask = ~np.ma.getmaskarray(band)
                clipped_raster_2d.append(np.where(band_mask, np.ma.getdata(band), 0).astype('float32', copy=False))
            clipped_raster_2d = np.asarray(clipped_raster_2d, dtype='float32')
            valid_data_mask = ~np.ma.getmaskarray(clipped_raster_orig[0])

        if grayscale and num_bands > 1:
            # Collapse multi-band sonar to single-band grayscale via standard luminance weights.
            weights = np.array([0.299, 0.587, 0.114][:num_bands], dtype='float32')
            weights /= weights.sum()
            clipped_raster_2d = np.tensordot(weights, clipped_raster_2d, axes=1).astype('float32', copy=False)
            num_bands = 1

        # Resize valid-data footprint to target_size for coverage checks and label masking.
        valid_data_mask_resized = resize(
            valid_data_mask.astype('uint8'),
            target_size,
            order=0,
            preserve_range=True,
            anti_aliasing=False,
            clip=True,
        ).astype('uint8')

        # Resize to target_size
        if num_bands == 1:
            # For single band, resize is straightforward
            clipped_raster_resized = resize(clipped_raster_2d, target_size, preserve_range=True, anti_aliasing=True).astype('uint8')
        else:
            # For multi-band (2 or 3), handle as multi-band
            # Transpose to (height, width, bands) for resize, then transpose back
            clipped_raster_transposed = np.transpose(clipped_raster_2d, (1, 2, 0))
            clipped_raster_resized_transposed = resize(clipped_raster_transposed, target_size + (num_bands,), preserve_range=True, anti_aliasing=True).astype('uint8')
            clipped_raster_resized = np.transpose(clipped_raster_resized_transposed, (2, 0, 1))

        # Measure sonar coverage by valid (non-nodata) footprint, not non-zero intensity.
        valid_data_percentage = np.count_nonzero(valid_data_mask_resized) / valid_data_mask_resized.size

        # Check if the cropped raster has enough valid sonar coverage.
        if valid_data_percentage >= minArea_percent:


            # Save the clipped raster and shapefile
            fileName = f"{outName}_{mosaicName}_{windowSize[0]}m_{win_coords}"
            out_raster_path = os.path.join(outSonDir, f"{fileName}.png")
            # out_shapefile_path = os.path.join(outMaskDir, f"{fileName}.shp")

            new_transform = rio.transform.from_bounds(
                window_bounds[0], window_bounds[1], window_bounds[2], window_bounds[3],
                target_size[1], target_size[0]
            )

            # Use valid-data footprint for masking labels so valid zero-intensity sonar is retained.
            clipped_raster_mask = valid_data_mask_resized

            with rio.open(
                out_raster_path,
                'w',
                driver='GTiff',
                height=target_size[0],
                width=target_size[1],
                count=num_bands,
                dtype=clipped_raster_resized.dtype,
                crs=sonRast.crs,
                transform=new_transform,
            ) as dst:
                if num_bands == 1:
                    dst.write(clipped_raster_resized, 1)
                else:
                    for b in range(num_bands):
                        dst.write(clipped_raster_resized[b], b + 1)

            # clipped_hmDF.to_file(out_shapefile_path)

            plot_image = clipped_raster_resized.copy() if doPlot else None
            del clipped_raster_resized

            # Get spatial dimensions from the band-limited raster
            if num_bands == 1:
                raster_height, raster_width = clipped_raster_2d.shape
            else:
                _, raster_height, raster_width = clipped_raster_2d.shape

            if export_empty_label:
                clipped_raster_resized = np.zeros(target_size, dtype='uint8')
            else:
                # Rasterize the clipped_hmDF based on the "value" field 
                # rasterize creates a single 2D output regardless of input bands
                valid_hm = clipped_hmDF[clipped_hmDF['value'].notna()].copy()
                if valid_hm.empty:
                    return _skip('mapped_non_rasterizable')
                else:
                    valid_hm['value'] = valid_hm['value'].astype('uint8')
                    shapes = ((geom, value) for geom, value in zip(valid_hm.geometry, valid_hm['value']))
                    rasterized_hmDF = rio.features.rasterize(
                        shapes,
                        out_shape=(raster_height, raster_width),
                        transform=clipped_transform,
                        fill=0,
                        dtype='uint8'
                    )

                    # Resize to target_size
                    clipped_raster_resized = resize(rasterized_hmDF, target_size, order=0, preserve_range=True, clip=True).astype('uint8')

                    # Mask the habitat map
                    clipped_raster_resized = (clipped_raster_resized * clipped_raster_mask).astype('uint8')

            plot_label_resized = clipped_raster_resized.copy()
            if export_empty_label and doPlot:
                if 'value' in clipped_hmDF.columns:
                    valid_hm_plot = clipped_hmDF[clipped_hmDF['value'].notna()].copy()
                    if not valid_hm_plot.empty:
                        valid_hm_plot['value'] = valid_hm_plot['value'].astype('uint8')
                        plot_shapes = ((geom, value) for geom, value in zip(valid_hm_plot.geometry, valid_hm_plot['value']))
                        rasterized_plot = rio.features.rasterize(
                            plot_shapes,
                            out_shape=(raster_height, raster_width),
                            transform=clipped_transform,
                            fill=0,
                            dtype='uint8'
                        )
                        plot_label_resized = resize(
                            rasterized_plot,
                            target_size,
                            order=0,
                            preserve_range=True,
                            clip=True
                        ).astype('uint8')
                        plot_label_resized = (plot_label_resized * clipped_raster_mask).astype('uint8')

            # Do not auto-fill unlabeled background with any class (e.g., mask/shadow).
            # This preserves explicit class labels and keeps unlabeled pixels as 0.

            # Save the rasterized habitat map
            out_rasterized_path = os.path.join(outMaskDir, f"{fileName}.png")
            with rio.Env(GDAL_CACHEMAX=64):
                with rio.open(
                    out_rasterized_path,
                    'w',
                    driver='GTiff',
                    height=clipped_raster_resized.shape[0],
                    width=clipped_raster_resized.shape[1],
                    count=1,
                    dtype=clipped_raster_resized.dtype,
                    crs=sonRast.crs,
                    transform=new_transform,
                ) as dst:
                    dst.write(clipped_raster_resized, 1)

            # Build reverse crosswalk mapping value -> class name for pixel count columns
            # Count pixels of each class present in the exported (resized) label tile
            pixel_values, pixel_counts = np.unique(clipped_raster_resized, return_counts=True)
            class_pixel_counts = {
                value_to_class_name.get(int(val), f'class_{int(val)}'): int(cnt)
                for val, cnt in zip(pixel_values, pixel_counts)
            }

            # Store everythining in a dictionary
            sampleInfo = {'sonar_image_path': out_raster_path,
                            'map_path': out_rasterized_path,
                            'file_name': fileName,
                            'mosaic': mosaic,
                            'habitat': shp,
                            'status': 'exported',
                            'tile_export_kind': 'zero_unclassified' if export_empty_label else 'classified',
                            'window_size': windowSize[0],
                            'width': clipped_raster_resized.shape[1],
                            'height': clipped_raster_resized.shape[0],
                            'x_min': window_bounds[0],
                            'y_min': window_bounds[1],
                            'x_max': window_bounds[2],
                            'y_max': window_bounds[3]}

            for cls_name, cnt in class_pixel_counts.items():
                sampleInfo[f'{cls_name}_pixel_count'] = cnt

            if doPlot:
                try:
                    if plot_image.ndim == 3:
                        base_rgb = np.transpose(plot_image, (1, 2, 0))[:, :, :3]
                    else:
                        base_rgb = np.repeat(plot_image[:, :, None], 3, axis=2)
                    base_rgb = base_rgb.astype('float32', copy=False)

                    label_img = np.squeeze(plot_label_resized)

                    class_color_map = {0: '#000000'}

                    dynamic_palette = [
                        '#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#56B4E9',
                        '#F0E442', '#332288', '#44AA99', '#117733', '#999933', '#AA4499',
                        '#88CCEE', '#882255', '#DDCC77', '#AA3377', '#66CCEE', '#228833',
                        '#4477AA', '#EE6677', '#BBBBBB', '#77AADD', '#EE8866', '#44BB99'
                    ]
                    valid_values = sorted(v for v in value_to_name if v > 0)
                    for idx, cls_value in enumerate(valid_values):
                        class_color_map[cls_value] = dynamic_palette[idx % len(dynamic_palette)]

                    color_label = np.zeros(label_img.shape + (3,), dtype='uint8')
                    for class_value, hex_color in class_color_map.items():
                        rgb = tuple(fromhex(hex_color.replace('#', '')[j:j+2]) for j in (0, 2, 4))
                        color_label[label_img == class_value] = rgb

                    composite = base_rgb.astype('uint8', copy=True)
                    labeled = label_img > 0
                    composite[labeled] = (
                        composite[labeled].astype('float32') * 0.70
                        + color_label[labeled].astype('float32') * 0.30
                    ).astype('uint8')

                    out_file = os.path.join(outPltDir, os.path.basename(out_raster_path))
                    os.makedirs(outPltDir, exist_ok=True)
                    Image.fromarray(composite.astype('uint8')).save(out_file, format='PNG')
                    del base_rgb, label_img, color_label, composite
                except Exception as e:
                    print(f"[ERROR] Exception in plotting: {str(e)}")
                finally:
                    plot_image = None

            return sampleInfo
        else:
            return _skip('low_sonar_coverage')
    except Exception as e:
        print(f"[ERROR] Exception in doMovWin_imgshp: {str(e)}")
        import traceback
        traceback.print_exc()
        return _skip('exception')

##========================================================       
def label_to_colors(
        img,
        mask,
        alpha,  # =128,
        colormap,  # =class_label_colormap, #px.colors.qualitative.G10,
        color_class_offset,  # =0,
        do_alpha,  # =True
        ):
        """
        Take MxN matrix containing integers representing labels and return an MxNx4
        matrix where each label has been replaced by a color looked up in colormap.
        colormap entries must be strings like plotly.express style colormaps.
        alpha is the value of the 4th channel
        color_class_offset allows adding a value to the color class index to force
        use of a particular range of colors in the colormap. This is useful for
        example if 0 means 'no class' but we want the color of class 1 to be
        colormap[0].
        """

        colormap = [
            tuple([fromhex(h[s : s + 2]) for s in range(0, len(h), 2)])
            for h in [c.replace("#", "") for c in colormap]
        ]

        cimg = np.zeros(img.shape[:2] + (3,), dtype="uint8")
        minc = np.min(img)
        maxc = np.max(img)

        for c in range(minc, maxc + 1):
            cimg[img == c] = colormap[(c + color_class_offset) % len(colormap)]

        cimg[mask == 1] = (0, 0, 0)

        if do_alpha is True:
            return np.concatenate(
                (cimg, alpha * np.ones(img.shape[:2] + (1,), dtype="uint8")), axis=2
            )
        else:
            return cimg
    
##========================================================
def fromhex(n):
    """hexadecimal to integer"""
    return int(n, base=16)       

#========================================================
def doMovWin(i: int,
             movWin: gpd.GeoDataFrame,
             mosaic: str,
             target_size: list,
             outSonDir: str,
             outName: str,
             minArea_percent: float,
             windowSize: tuple,
             reclassify: dict={},
             save_rgb: bool = False,
             grayscale: bool = False,
             ):

    mosaicName = os.path.basename(mosaic)

    # Open the raster
    with rio.open(mosaic) as sonRast:

        window_geom = movWin.geometry

        # Get the bounds
        window_bounds = window_geom.bounds

        win_coords = ''
        for b in window_bounds:
            b = int(round(b, 0))

            win_coords += str(b)+'_'

        win_coords = win_coords[:-1]
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', rio.errors.NodataShadowWarning)
                clipped_mosaic_all, clipped_transform = mask(sonRast, [window_geom], crop=True, filled=False)

            # mask(crop=True) trims windows that overhang the raster's right/bottom
            # edge, but the tile is later georeferenced to the full window bounds,
            # which would stretch it past the mosaic. Pad back to the full window.
            full_w = int(round((window_bounds[2] - window_bounds[0]) / sonRast.res[0]))
            full_h = int(round((window_bounds[3] - window_bounds[1]) / sonRast.res[1]))
            if clipped_mosaic_all.shape[1:] != (full_h, full_w):
                col_off = max(0, int(round((clipped_transform.c - window_bounds[0]) / sonRast.res[0])))
                row_off = max(0, int(round((window_bounds[3] - clipped_transform.f) / sonRast.res[1])))
                n_bands, c_h, c_w = clipped_mosaic_all.shape
                c_h = min(c_h, full_h - row_off)
                c_w = min(c_w, full_w - col_off)
                padded_data = np.zeros((n_bands, full_h, full_w), dtype=clipped_mosaic_all.dtype)
                padded_mask = np.ones((n_bands, full_h, full_w), dtype=bool)
                padded_data[:, row_off:row_off + c_h, col_off:col_off + c_w] = np.ma.getdata(clipped_mosaic_all)[:, :c_h, :c_w]
                padded_mask[:, row_off:row_off + c_h, col_off:col_off + c_w] = np.ma.getmaskarray(clipped_mosaic_all)[:, :c_h, :c_w]
                clipped_mosaic_all = np.ma.array(padded_data, mask=padded_mask)
            # Match the training-tile grayscale conversion when requested.
            if grayscale and sonRast.count > 1:
                band_count = min(sonRast.count, 3)
                bands = np.asarray([
                    np.where(~np.ma.getmaskarray(clipped_mosaic_all[b]),
                             np.ma.getdata(clipped_mosaic_all[b]), 0).astype('float32', copy=False)
                    for b in range(band_count)
                ], dtype='float32')
                weights = np.array([0.299, 0.587, 0.114][:band_count], dtype='float32')
                weights /= weights.sum()
                clipped_mosaic = np.ma.array(
                    np.tensordot(weights, bands, axes=1),
                    mask=np.ma.getmaskarray(clipped_mosaic_all[0]),
                )
            else:
                # Work from the first band for tiling while preserving valid-data semantics.
                clipped_mosaic = clipped_mosaic_all[0, :, :]
            clipped_data = clipped_mosaic.data

            # Some orthomosaics carry both a nodata attribute and an alpha
            # band; when both are present GDAL/rasterio silently prefers the
            # nodata attribute (NodataShadowWarning), which can mismark real
            # data as invalid (e.g. legitimately dark pixels equal to nodata)
            # or leave true edge padding unmasked. Read the alpha band's own
            # pixel values directly to sidestep that ambiguity whenever it's
            # present.
            has_alpha = sonRast.count >= 2 and sonRast.colorinterp[-1] == ColorInterp.alpha
            if has_alpha:
                alpha_data = np.ma.getdata(clipped_mosaic_all[-1])
                valid_mask = alpha_data != 0
            else:
                valid_mask = ~np.ma.getmaskarray(clipped_mosaic)

                if sonRast.nodata is not None:
                    valid_mask &= (clipped_data != sonRast.nodata)

            # np.isnan is only meaningful for floating-point dtypes
            if np.issubdtype(clipped_data.dtype, np.floating):
                valid_mask &= ~np.isnan(clipped_data)

            # Check if there is any valid data in clipped mosaic.
            if np.any(valid_mask):
                # Resize to target_size
                # clipped_raster_resized = resize(clipped_mosaic, target_size, preserve_range=True, anti_aliasing=True).astype('uint8')
                clipped_raster_resized = np.where(valid_mask, clipped_data, 0)

                signal_mask = valid_mask & (clipped_raster_resized != 0)

                # If reclassify is provided, reclassify the raster
                if reclassify:
                    reclass_map = np.vectorize(reclassify.get)(clipped_raster_resized, clipped_raster_resized)
                    clipped_raster_resized = reclass_map.astype('uint8')
                    signal_mask = valid_mask & (clipped_raster_resized != 0)

                # minArea_percent is defined by non-zero coverage, not just unmasked pixels.
                non_zero_percentage = np.count_nonzero(signal_mask) / signal_mask.size

                if i == 0:
                    print(f'[doMovWin diag] window 0: dtype={clipped_data.dtype}, nodata={sonRast.nodata}, '
                          f'valid_pix={np.count_nonzero(valid_mask)}/{valid_mask.size}, '
                          f'non_zero_pct={non_zero_percentage:.3f}, threshold={minArea_percent}')

                # Keep windows with enough valid data coverage.
                if non_zero_percentage >= minArea_percent:
                        # Recalculate the transform for the resized raster
                    new_transform = rio.transform.from_bounds(
                        window_bounds[0], window_bounds[1], window_bounds[2], window_bounds[3],
                        target_size[1], target_size[0]
                    )

                    # Save the clipped raster and shapefile
                    mosaicName = mosaicName.split('.tif')[0]
                    if outName:
                        fileName = f"{outName}_{mosaicName}_{windowSize[0]}m_{win_coords}"
                    else:
                        fileName = f"{mosaicName}_{windowSize[0]}m_{win_coords}"
                    out_raster_path = os.path.join(outSonDir, f"{fileName}.png")

                    if save_rgb and not grayscale and sonRast.count >= 3:
                        # Save 3-band RGB output
                        rgb_data = np.stack([
                            np.where(valid_mask, clipped_mosaic_all[b].data, 0).astype(np.uint8)
                            for b in range(3)
                        ], axis=0)  # shape: (3, H, W)
                        with rio.open(
                            out_raster_path,
                            'w',
                            driver='GTiff',
                            height=rgb_data.shape[1],
                            width=rgb_data.shape[2],
                            count=3,
                            dtype=rgb_data.dtype,
                            crs=sonRast.crs,
                            transform=new_transform,
                        ) as dst:
                            dst.write(rgb_data)
                    else:
                        with rio.open(
                            out_raster_path,
                            'w',
                            driver='GTiff',
                            height=clipped_raster_resized.shape[0],
                            width=clipped_raster_resized.shape[1],
                            count=1,
                            dtype=clipped_raster_resized.dtype,
                            crs=sonRast.crs,
                            transform=new_transform,
                        ) as dst:
                            dst.write(clipped_raster_resized, 1)

                    

                    # Store everythining in a dictionary
                    sampleInfo = {'mosaic': out_raster_path,
                                    'window_size': windowSize[0],
                                    'x_min': window_bounds[0],
                                    'y_min': window_bounds[1],
                                    'x_max': window_bounds[2],
                                    'y_max': window_bounds[3],
                                    'total_pix': clipped_raster_resized.shape[0]*clipped_raster_resized.shape[1],
                                    'nonzero_prop': non_zero_percentage,
                                    'geometry': movWin.geometry}

                    return sampleInfo
                # else: threshold not met — window rejected by minArea_percent
            else:
                if i == 0:
                    print(f'[doMovWin diag] window 0: NO valid pixels after masking '
                          f'(dtype={clipped_data.dtype}, nodata={sonRast.nodata}, '
                          f'shape={clipped_data.shape})')

        except Exception as _e:
            import traceback
            if i < 3:
                print(f'[doMovWin ERROR] window {i}: {_e}')
                traceback.print_exc()

#========================================================
def avg_npz_files_batch(df: pd.DataFrame,
                        win: pd.Series,
                        arr_shape: tuple,
                        in_dir: str,
                        out_dir: str,
                        outName: str,
                        windowSize_m: tuple,
                        epsg: int,
                        ):
    
    '''
    '''

    win_minx, win_miny, win_maxx, win_maxy = win.geometry.bounds

    # Calculate pixel size for the window array (arr_shape expected = (bands, height, width))
    try:
        win_bands, win_height, win_width = arr_shape
    except Exception:
        # fallback in case arr_shape was provided as (height, width) or similar
        if len(arr_shape) == 2:
            win_bands = 1
            win_height, win_width = arr_shape
        else:
            raise

    # We'll use rasterio transforms to map world coordinates -> pixel indices.
    # This handles negative coordinates and the image row/col orientation correctly.


    win_coords = ''
    for b in win.geometry.bounds:
        b = int(round(b, 0))

        win_coords += str(b)+'_'

    win_coords = win_coords[:-1]

    # Find overlapping npz files
    overlaps = df[
        (df['x_min'] < win_maxx) & (df['x_max'] > win_minx) &
        (df['y_min'] < win_maxy) & (df['y_max'] > win_miny)
    ]

    if overlaps.empty:
        return

    # Determine output array shape for this window (bands, height, width)
    sum_arr = np.zeros((win_bands, win_height, win_width), dtype=np.float64)
    count_arr = np.zeros((win_height, win_width), dtype=np.int32)
    valid_sum_arr = np.zeros((win_height, win_width), dtype=np.float64)

    for _, row in overlaps.iterrows():
        base = os.path.splitext(os.path.basename(row['mosaic']))[0]
        npz_path = os.path.join(in_dir, f"{base}.npz")
        npz = np.load(npz_path)
        arr = npz['softmax']
        # 'valid' flags real sonar data vs. nodata/zero-padding; older npz
        # files without this key are treated as fully valid for backward compat.
        valid_arr = npz['valid'].astype(np.float32) if 'valid' in npz.files else None
        # array geospatial bounds for this tile
        arr_minx, arr_miny, arr_maxx, arr_maxy = row[['x_min', 'y_min', 'x_max', 'y_max']]
        # Ensure arr has shape (bands, height, width)
        if arr.ndim == 2:
            # single band -> (1, H, W)
            arr = arr[np.newaxis, ...]
        arr_bands, arr_h, arr_w = arr.shape
        if valid_arr is None:
            valid_arr = np.ones((arr_h, arr_w), dtype=np.float32)
        # compute pixel sizes for this array (float)
        arr_pixel_size_x = (arr_maxx - arr_minx) / float(arr_w)
        arr_pixel_size_y = (arr_maxy - arr_miny) / float(arr_h)


        # Calculate overlap in world coordinates
        overlap_minx = max(win_minx, arr_minx)
        overlap_maxx = min(win_maxx, arr_maxx)
        overlap_miny = max(win_miny, arr_miny)
        overlap_maxy = min(win_maxy, arr_maxy)

        # Build transforms for window and tile arrays
        try:
            transform_win = rio.transform.from_bounds(win_minx, win_miny, win_maxx, win_maxy, win_width, win_height)
            transform_arr = rio.transform.from_bounds(arr_minx, arr_miny, arr_maxx, arr_maxy, arr_w, arr_h)

            # Map overlap box corners to fractional pixel coordinates.
            # Use top-left (minx, maxy) and bottom-right (maxx, miny) to get correct row ordering.
            win_col0, win_row0 = ~transform_win * (overlap_minx, overlap_maxy)
            win_col1, win_row1 = ~transform_win * (overlap_maxx, overlap_miny)

            arr_col0, arr_row0 = ~transform_arr * (overlap_minx, overlap_maxy)
            arr_col1, arr_row1 = ~transform_arr * (overlap_maxx, overlap_miny)

            # Convert fractional to integer pixel slice indices (start inclusive, end exclusive).
            win_x0 = int(np.floor(min(win_col0, win_col1)))
            win_x1 = int(np.ceil(max(win_col0, win_col1)))
            win_y0 = int(np.floor(min(win_row0, win_row1)))
            win_y1 = int(np.ceil(max(win_row0, win_row1)))

            arr_x0 = int(np.floor(min(arr_col0, arr_col1)))
            arr_x1 = int(np.ceil(max(arr_col0, arr_col1)))
            arr_y0 = int(np.floor(min(arr_row0, arr_row1)))
            arr_y1 = int(np.ceil(max(arr_row0, arr_row1)))
        except Exception:
            # Fallback to previous pixel-size approach if transforms fail for any reason
            win_x0 = int(np.floor((overlap_minx - win_minx) / ((win_maxx - win_minx) / float(win_width))))
            win_x1 = int(np.ceil((overlap_maxx - win_minx) / ((win_maxx - win_minx) / float(win_width))))
            win_y0 = int(np.floor((overlap_miny - win_miny) / ((win_maxy - win_miny) / float(win_height))))
            win_y1 = int(np.ceil((overlap_maxy - win_miny) / ((win_maxy - win_miny) / float(win_height))))

            arr_x0 = int(np.floor((overlap_minx - arr_minx) / arr_pixel_size_x))
            arr_x1 = int(np.ceil((overlap_maxx - arr_minx) / arr_pixel_size_x))
            arr_y0 = int(np.floor((overlap_miny - arr_miny) / arr_pixel_size_y))
            arr_y1 = int(np.ceil((overlap_maxy - arr_miny) / arr_pixel_size_y))

        # Clamp indices to array bounds
        win_x0 = max(0, min(win_width, win_x0))
        win_x1 = max(0, min(win_width, win_x1))
        win_y0 = max(0, min(win_height, win_y0))
        win_y1 = max(0, min(win_height, win_y1))

        arr_x0 = max(0, min(arr_w, arr_x0))
        arr_x1 = max(0, min(arr_w, arr_x1))
        arr_y0 = max(0, min(arr_h, arr_y0))
        arr_y1 = max(0, min(arr_h, arr_y1))

        # Determine slice shapes
        win_h = win_y1 - win_y0
        win_w = win_x1 - win_x0
        arr_h_slice = arr_y1 - arr_y0
        arr_w_slice = arr_x1 - arr_x0

        if win_h > 0 and win_w > 0 and arr_h_slice > 0 and arr_w_slice > 0:
            # If the shapes differ by 1 due to rounding, try to align by trimming the larger
            # slice to match the smaller one (this is conservative and avoids broadcasting issues).
            use_h = min(win_h, arr_h_slice)
            use_w = min(win_w, arr_w_slice)

            win_ys = slice(win_y0, win_y0 + use_h)
            win_xs = slice(win_x0, win_x0 + use_w)
            arr_ys = slice(arr_y0, arr_y0 + use_h)
            arr_xs = slice(arr_x0, arr_x0 + use_w)

            # accumulate
            sum_arr[:, win_ys, win_xs] += arr[:, arr_ys, arr_xs]
            count_arr[win_ys, win_xs] += 1
            valid_sum_arr[win_ys, win_xs] += valid_arr[arr_ys, arr_xs]

    # Avoid division by zero
    avg_arr = np.divide(sum_arr, count_arr, out=np.zeros_like(sum_arr), where=count_arr != 0)
    # Fraction of contributing tiles that had real (non-nodata) sonar data at each pixel
    valid_frac = np.divide(valid_sum_arr, count_arr, out=np.zeros_like(valid_sum_arr), where=count_arr != 0)

    # print('\n\n', avg_arr)

    # Save to npz
    # Tag output with the dominant source mosaic (transect) so per-window
    # files stay unique/traceable when multiple transects are processed together.
    if 'source_mosaic' in overlaps.columns and not overlaps['source_mosaic'].empty:
        mosaic_tag = overlaps['source_mosaic'].mode().iloc[0]
        contributing_sources = sorted(overlaps['source_mosaic'].dropna().unique().tolist())
    else:
        mosaic_tag = None
        contributing_sources = []

    # Save the clipped raster and shapefile
    name_parts = [p for p in (outName, mosaic_tag) if p]
    name_parts.append(f"{windowSize_m[0]}m_{win_coords}")
    fileName = '_'.join(name_parts)
    out_npz = os.path.join(out_dir, f"{fileName}.npz")

    # df['npz'] = out_npz

    np.savez_compressed(out_npz, softmax=avg_arr, valid=valid_frac.astype(np.float32))


    # Create output DataFrame row
    df = pd.DataFrame({
        'npz': [out_npz],
        'window_size': [windowSize_m[0]],
        'x_min': [win_minx],
        'y_min': [win_miny],
        'x_max': [win_maxx],
        'y_max': [win_maxy],
        'total_pix': [avg_arr.shape[1]*avg_arr.shape[2]],
        'nonzero_prop': [np.count_nonzero(avg_arr) / avg_arr.size if avg_arr.size > 0 else 0],
        'source_mosaic': [mosaic_tag],
        'source_mosaics': [';'.join(contributing_sources)],
    })


    # Convert to GeoDataFrame
    geometry = box(win_minx, win_miny, win_maxx, win_maxy)
    # df['geometry'] = gpd.GeoSeries.from_bounds(win_minx, win_miny, win_maxx, win_maxy, crs=f"EPSG:{epsg}").geometry
    df['geometry'] = gpd.GeoSeries([geometry], crs=f"EPSG:{epsg}").values

    # Cleanup files from memory
    npz.close()
    npz = None

    return df

#========================================================
def avg_npz_files(df: pd.DataFrame,
                  in_dir: str,
                  out_dir: str,
                  outName: str,
                  windowSize_m: tuple,
                  stride: int,
                  epsg: int,
                  threadCnt: int=4,
                #   overlap_threshold: float = 30.0,
                  ):
    '''
    Average overlapping npz files
    '''

    # Get non-overlapping moving window geodataframe
    movWin = getMovingWindow(df=df, windowSize=windowSize_m, windowStride_m=stride, epsg=epsg)

    geometries = [loads(geom) if isinstance(geom, str) else geom for geom in df['geometry']]
    footprint = gpd.GeoDataFrame(df, geometry=geometries, crs=f"EPSG:{epsg}")
    # Dissolve to a single footprint polygon
    footprint = footprint.dissolve().reset_index(drop=True)

    # debug
    # save footprint to shapefile
    footprint.to_file(os.path.join(out_dir, 'Footprint.shp'), driver='ESRI Shapefile')

    # print(footprint)
    # print(movWin)

    # Spatially join to find movWin that overlap with the dissolved footprint
    joined = gpd.sjoin(movWin, footprint[['geometry']], how='inner', predicate='intersects')
    # Keep only unique movWin entries (in case multiple footprints overlap same window)
    movWin = movWin.loc[joined.index.unique()].reset_index(drop=True)
    
    # # Alternative: Calculate overlap percentage for each movWin
    # dissolved_footprint = footprint.geometry.iloc[0]
    # movWin['overlap_area'] = movWin.geometry.intersection(dissolved_footprint).area
    # movWin['window_area'] = movWin.geometry.area
    # movWin['overlap_percent'] = (movWin['overlap_area'] / movWin['window_area']) * 100
    # 
    # # Filter windows with at least X.X% overlap
    # movWin = movWin[movWin['overlap_percent'] >= overlap_threshold].reset_index(drop=True)
    # print(f"Windows with >= {overlap_threshold}% overlap: {len(movWin)}")
    
    # print(movWin)
    
    # Save moving window to shapefile
    out_file = os.path.join(out_dir, 'Map_Tiles.shp')
    movWin.to_file(out_file, driver='ESRI Shapefile')

    # Assume all arrays have the same shape and resolution
    # Load one sample to get array shape and pixel size
    base = os.path.splitext(os.path.basename(df.iloc[0]['mosaic']))[0]
    base = base.split('.png')[0]
    npz_path = os.path.join(in_dir, f"{base}.npz")
    sample_npz = np.load(npz_path)
    arr_shape = sample_npz['softmax'].shape

    # Use joblib to parallelize the averaging process
    completed = Parallel(n_jobs=threadCnt, return_as='generator')(
        delayed(avg_npz_files_batch)(df, win, arr_shape, in_dir, out_dir, outName, windowSize_m, epsg)
        for idx, win in movWin.iterrows()
    )
    results = list(tqdm(completed, total=len(movWin), desc="Processing windows"))

    results = [res for res in results if res is not None]
    results = pd.concat(results, ignore_index=True)

    results = gpd.GeoDataFrame(results, geometry='geometry', crs=movWin.crs)                    

    return results


#========================================================
def label_array_to_raster(df, out_dir: str, outName: str, minPatchSize: float, windowSize_m: tuple, epsg: int, valid_threshold: float = 0.5):
    """
    Create a georeferenced single-band GeoTIFF from an npz softmax array.

    Parameters
    - row: single-row DataFrame or Series containing at least 'npz' (path) and 'geometry' (bounding box)
    - out_dir: directory to write the GeoTIFF
    - outName: optional prefix for output filename
    - windowSize_m: tuple (size, size) used for naming (only first element used)
    - epsg: integer EPSG code for CRS

    Returns
    - out_path (str) on success, None on failure
    """

    # Load npz
    npz = np.load(df['npz'])

    softmax = npz['softmax']

    label = np.argmax(softmax, axis=0).astype(np.uint8)  # Assuming softmax shape is (classes, height, width)
    # label += 1

    # Mask out pixels with insufficient real (non-nodata) sonar coverage so
    # predictions don't bleed beyond the mosaic's actual data footprint.
    if 'valid' in npz.files:
        valid_frac = npz['valid']
        label[valid_frac < valid_threshold] = 0

    geom = df['geometry']
    # geometry may be a shapely geometry or a GeoSeries element
    if isinstance(geom, (list, np.ndarray)):
        geom = geom[0]
    minx, miny, maxx, maxy = geom.bounds

    height, width = label.shape
    transform = rio.transform.from_bounds(minx, miny, maxx, maxy, width, height)

    # Get pixel size
    pix_m = (maxx - minx) / width

    # Remove small objects from label
    label = filterLabel(label, min_size=minPatchSize, pix_m=pix_m)

    os.makedirs(out_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(df['npz']))[0]
    if outName:
        out_fname = f"{outName}_{base}_{windowSize_m[0]}m.tif"
    else:
        out_fname = f"{base}_{windowSize_m[0]}m.tif"
    out_path = os.path.join(out_dir, out_fname)

    # Prepare colors
    class_colormap = {0: '#3366CC',
                        1: '#DC3912',
                        2: '#FF9900',
                        3: '#109618',
                        4: '#990099', 
                        5: '#0099C6',
                        6: '#DD4477',
                        7: '#66AA00',
                        8: '#B82E2E'}
    
    for k, v in class_colormap.items():
        rgb = ImageColor.getcolor(v, 'RGB')
        class_colormap[k] = rgb

    with rio.open(
        out_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype=label.dtype,
        crs=f"EPSG:{epsg}",
        transform=transform,
    ) as dst:
        dst.nodata = 0
        dst.write(label, 1)
        dst.write_colormap(1, class_colormap)

    # Ensure file was closed properly
    dst.close()
    dst = None
    npz.close()
    npz = None

    return out_path



#=======================================================================
def filterLabel(l, min_size, pix_m, df=None):
    '''
    For a classified label, small holes/objects are removed,
    and pixels classified as NoData are removed and adjecent class is
    filled in it's place.

    ----------
    Parameters
    ----------

    ----------------------------
    Required Pre-processing step
    ----------------------------

    -------
    Returns
    -------

    --------------------
    Next Processing Step
    --------------------
    '''
    # # # Get pixel size (in meters)
    # # pix_m = self.pixM
    # pix_m = df['pixM'].values[0] if df is not None else 0.02


    # Convert min size to pixels
    min_size = int(min_size/pix_m)

    # Set nan's to zero
    l = np.nan_to_num(l, nan=0).astype('uint8')

    # Label all regions
    lbl = sklabel(l)

    # First set small objects to background value (0); skip call if only one label to avoid skimage warning
    if lbl.max() <= 1:
        noSmall = lbl
    else:
        noSmall = _remove_small_objects_compat(lbl, min_size)

    # Punch holes in original label
    holes = (noSmall != 0)

    l = l*holes

    # Remove small holes
    # Convert l to binary
    binary_objects = l.astype(bool)
    # Remove the holes
    binary_filled = _remove_small_holes_compat(binary_objects, min_size)
    # Recover classification with holes filled
    objects_filled = watershed(binary_filled, l, mask=binary_filled)

    return objects_filled

# def label_array_to_shapefile(df, in_dir, out_dir, outName, windowSize_m, epsg):
#     """
#     Convert a label array to polygons and save as a shapefile.

#     label: 2D numpy array of class labels
#     transform: affine transform for the array (e.g., from rasterio)
#     out_shp: output shapefile path
#     """

#     # Load npz
#     # base = os.path.splitext(os.path.basename(df.iloc[0]['mosaic']))[0]
#     # npz_path = os.path.join(in_dir, f"{base}.npz")
#     npz = np.load(df['npz'].values[0])

#     softmax = npz['softmax']
#     label = np.argmax(softmax, axis=0).astype(np.uint8)  # Assuming softmax shape is (classes, height, width)

#     # x_min, y_min, x_max, y_max = df[['x_min', 'y_min', 'x_max', 'y_max']].values[0]

#     # transform = rio.transform.from_bounds(x_min, y_min, x_max, y_max, label.shape[1], label.shape[0])

#     geometry = df['geometry'].values[0]
#     transform = rio.transform.from_bounds(*geometry.bounds, label.shape[1], label.shape[0])

#     # Generate polygons from the label array
#     mask = label != 0  # Optional: mask out background if label 0 is background
#     results = (
#         {'properties': {'class': int(v)}, 'geometry': s}
#         for s, v in shapes(label, mask=mask, transform=transform)
#     )

#     # Convert to GeoDataFrame
#     geoms = []
#     classes = []
#     for result in results:
#         geoms.append(shape(result['geometry']))
#         classes.append(result['properties']['class'])
#     gdf = gpd.GeoDataFrame({'class': classes, 'geometry': geoms}, crs=f"EPSG:{epsg}")

#     # # Save to shapefile
#     # gdf.to_file(out_shp)

#     if len(gdf) == 0:
#         return None
    
#     return gdf

# #========================================================
# def label_array_to_raster(df, in_dir, out_dir, outName, windowSize_m, epsg, filt=50):
#     """
#     Convert a label array to polygons and save as a gtiff.

#     label: 2D numpy array of class labels
#     transform: affine transform for the array (e.g., from rasterio)
#     out_shp: output shapefile path
#     """

#     # Load npz
#     # base = os.path.splitext(os.path.basename(df.iloc[0]['mosaic']))[0]
#     # npz_path = os.path.join(in_dir, f"{base}.npz")
#     npz = np.load(df['npz'].values[0])

#     softmax = npz['softmax']
#     label = np.argmax(softmax, axis=0).astype(np.uint8)  # Assuming softmax shape is (classes, height, width)

#     #################################
#     # Prepare pixel (pix) coordinates
#     ## Pix coordinates describe the size of the coordinates in pixels
#     ## Coordinate Order
#     ## top left of dat == port(range, 0)
#     ## bot left of dat == star(range, 0)
#     ## top next == port(range, 0+filt)
#     ## bottom next == star(range, 0+filt)
#     ## ....
#     rows, cols = label.shape # Determine number rows/cols
#     pix_cols = np.array([0, cols-1]) # Create array of column indices
#     pix_rows = np.array([0, rows-1]) # Create array of row indices
#     pix_rows, pix_cols = np.meshgrid(pix_rows, pix_cols) # Create grid arrays that we can stack together
#     pixAll = np.dstack([pix_rows.flat, pix_cols.flat])[0] # Stack arrays to get final map of pix pixel coordinats [[row1, col1], [row2, col1], [row1, col2], [row2, col2]...]

#     #######################################
#     # Prepare destination (dst) coordinates
#     ## Destination coordinates describe the geographic location in lat/lon
#     ## or easting/northing that directly map to the pix coordinates.

#     ###
#     # Get top (port range) coordinates
#     trkMeta = pd.read_csv(portTrkMetaFile)
#     trkMeta = trkMeta[trkMeta['chunk_id']==chunk].reset_index(drop=False) # Filter df by chunk_id

#     # Get range (outer extent) coordinates [xR, yR] to transposed numpy arrays
#     xTop, yTop = trkMeta[xRange].to_numpy().T, trkMeta[yRange].to_numpy().T
#     xyTop = np.vstack((xTop, yTop)).T # Stack the arrays

#     ###
#     # Get bottom (star range) coordinates
#     trkMeta = pd.read_csv(starTrkMetaFile)
#     trkMeta = trkMeta[trkMeta['chunk_id']==chunk].reset_index(drop=False) # Filter df by chunk_id

#     # Get range (outer extent) coordinates [xR, yR] to transposed numpy arrays
#     xBot, yBot = trkMeta[xRange].to_numpy().T, trkMeta[yRange].to_numpy().T
#     xyBot = np.vstack((xBot, yBot)).T # Stack the arrays

#     # Stack the coordinates (port[0,0], star[0,0], port[1,1]...) following
#     ## pattern of pix coordinates
#     dstAll = np.empty([len(xyTop)+len(xyBot), 2]) # Initialize appropriately sized np array
#     dstAll[0::2] = xyTop # Add port range coordinates
#     dstAll[1::2] = xyBot # Add star range coordinates

#     # Filter dst using previously made mask
#     dst = dstAll[mask]

#     ########################
#     # Perform transformation
#     # PiecewiseAffineTransform
#     # tform = PiecewiseAffineTransform()
#     tform = FastPiecewiseAffineTransform()
#     tform.estimate(pixAll, dst)

#     # First get the min/max values for x,y geospatial coordinates
#     x_min, y_min, x_max, y_max = df[['x_min', 'y_min', 'x_max', 'y_max']].values[0]

#     # Calculate x,y resolution of a single pixel
#     xres = (x_max - x_min) / windowSize_m
#     yres = (y_max - y_min) / windowSize_m

#     # Calculate transformation matrix by providing geographic coordinates
#     ## of upper left corner of the image and the pixel size
#     transform = from_origin(x_min - xres/2, y_max - yres/2, xres, yres)

#     # Warp image from the input shape to output shape
#     out = warp(label.T,
#                 tform.inverse,
#                 output_shape=(windowSize_m, windowSize_m),
#                 mode='constant',
#                 cval=np.nan,
#                 clip=False,
#                 preserve_range=True)

#     # Rotate 180 and flip
#     # https://stackoverflow.com/questions/47930428/how-to-rotate-an-array-by-%C2%B1-180-in-an-efficient-way
#     out = np.flip(np.flip(np.flip(out,1),0),1).astype('uint8')

#     # Prepare colors
#     class_colormap = {0: '#3366CC',
#                         1: '#DC3912',
#                         2: '#FF9900',
#                         3: '#109618',
#                         4: '#990099', 
#                         5: '#0099C6',
#                         6: '#DD4477',
#                         7: '#66AA00',
#                         8: '#B82E2E'}
    
#     for k, v in class_colormap.items():
#         rgb = ImageColor.getcolor(v, 'RGB')
#         class_colormap[k] = rgb

#     # Prepare output file name
#     npz_name = os.path.splitext(os.path.basename(df['npz'].values[0]))[0]
#     if outName:
#         gtiff = os.path.join(out_dir, f"{outName}_{npz_name}_{windowSize_m[0]}m.tif")
#     else:
#         gtiff = os.path.join(out_dir, f"{npz_name}_{windowSize_m[0]}m.tif")

#     print(gtiff)

#     # Export georectified image
#     with rio.open(
#         gtiff,
#         'w',
#         driver='GTiff',
#         height=out.shape[0],
#         width=out.shape[1],
#         count=1,
#         dtype=out.dtype,
#         crs=epsg,
#         transform=transform,
#         compress='lzw'
#         ) as dst:
#             dst.nodata=0
#             dst.write(out,1)
#             dst.write_colormap(1, class_colormap)
#             dst=None
    
#     print('yep')

#========================================================
def map_npzs(df: pd.DataFrame, 
             in_dir: str, 
             out_dir: str, 
             minPatchSize: float,
             outName: str, 
             windowSize_m: tuple, 
             epsg: int,
             threadCnt: int=4,
             valid_threshold: float=0.5):

    '''
    '''

    # # Iterate each row
    # # for idx, row in tqdm(df.iterrows(), total=len(df), desc="Mapping npz files"):

    # r = Parallel(n_jobs=-1, verbose=10)(
    #     delayed(label_array_to_shapefile)(df, in_dir, out_dir, outName, windowSize_m, epsg)
    #     for idx, win in tqdm(df.iterrows(), total=len(df), desc="Processing windows")
    #     )
    
    # # Concatenate results
    # if not os.path.exists(out_dir):
    #     os.makedirs(out_dir)

    # if len(r) == 0:
    #     print("No valid polygons found in any npz files.")
    #     return None
    # r = pd.concat(r, ignore_index=True)

    # if outName:
    #     out_shp = os.path.join(out_dir, f"{outName}.shp")
    # else:
    #     out_shp = os.path.join(out_dir, 'mapped_polygons.shp')

    # r.to_file(out_shp, driver='ESRI Shapefile')

    # r = Parallel(n_jobs=-1, verbose=10)(
    #     delayed(label_array_to_raster)(df, in_dir, out_dir, outName, windowSize_m, epsg)
    #     for idx, win in tqdm(df.iterrows(), total=len(df), desc="Processing windows")
    #     )

    # Drop rows with null geometry
    df = df[~df['geometry'].isnull()].reset_index(drop=True)

    # Drop geometry column
    df = df.drop(columns=['geometry'])

    # r = Parallel(n_jobs=-1, verbose=10)(
    #     delayed(label_array_to_raster)(df.iloc[idx], out_dir, outName, windowSize_m, epsg)
    #     for idx, win in tqdm(df.iterrows(), total=len(df), desc="Processing windows")
    #     )

    # Create valid geometry column in dataframe from xmin, ymin, xmax, ymax
    def _make_geom_from_bounds(row):
        try:
            xmin = float(row['x_min'])
            ymin = float(row['y_min'])
            xmax = float(row['x_max'])
            ymax = float(row['y_max'])
            # ignore degenerate boxes
            if xmin >= xmax or ymin >= ymax:
                return None
            return box(xmin, ymin, xmax, ymax)
        except Exception:
            return None

    # build geometry column and drop invalid rows
    df['geometry'] = df.apply(_make_geom_from_bounds, axis=1)

    # convert to GeoDataFrame with provided epsg
    df = gpd.GeoDataFrame(df, geometry='geometry', crs=f"EPSG:{epsg}")
    
    # Export labels to geotiffs in parallel
    # for idx, row in tqdm(df.iterrows(), total=len(df), desc="Mapping npz files"):
    #     label_array_to_raster(row, out_dir, outName, windowSize_m, epsg)

    total_maps = len(df)
    map_tifs = Parallel(n_jobs=threadCnt)(delayed(label_array_to_raster)(df.iloc[i], out_dir, outName, minPatchSize, windowSize_m, epsg, valid_threshold) for i in tqdm(range(total_maps)))

    df['map_tif'] = map_tifs

    return df
    

# =========================================================
class FastPiecewiseAffineTransform(PiecewiseAffineTransform):
    def __call__(self, coords):
        coords = np.asarray(coords)

        simplex = self._tesselation.find_simplex(coords)

        affines = np.array(
            [self.affines[i].params for i in range(len(self._tesselation.simplices))]
        )[simplex]

        pts = np.c_[coords, np.ones((coords.shape[0], 1))]

        result = np.einsum("ij,ikj->ik", pts, affines)
        result[simplex == -1, :] = -1

        return result        

#========================================================
def mosaic_maps(
        imgsToMosaic,
        outDir,
        outName,
        overview=True,
        bands=[1]
        ):

    # Create vrt
    outVRT = create_vrt(imgsToMosaic=imgsToMosaic, outDir=outDir, outName=outName, bands=bands)

    outTIF = outVRT.replace('.vrt', '.tif')

    # Create GeoTiff from vrt
    ds = gdal.Open(outVRT)

    kwargs = {'format': 'GTiff',
                'creationOptions': ['NUM_THREADS=ALL_CPUS', 'COMPRESS=LZW', 'TILED=YES']
                }
    
    # Create geotiff
    gdal.Translate(outTIF, ds, **kwargs)

    # Generate overviews
    if overview:
        dest = gdal.Open(outTIF, 1)
        gdal.SetConfigOption('COMPRESS_OVERVIEW', 'DEFLATE')
        dest.BuildOverviews('nearest', [2 ** j for j in range(1,10)])

    os.remove(outVRT) # Remove vrt

#========================================================
def maps2Shp(map_files: list, 
             outDir: str,
             outName: str,
             configFile: str,
             minPatchSize: float=1.0,
             bands: list=[1],
             smoothShp: bool=False,
             smoothTol_m: float=0.25
             ):


    # Create vrt
    outVRT = create_vrt(imgsToMosaic=map_files, outDir=outDir, outName=outName, bands=bands)

    # Get class names from json
    # Open model configuration file
    with open(configFile) as file:
        config = json.load(file)
    class_name_map = _get_class_name_map(config)

    # https://gis.stackexchange.com/questions/340284/converting-raster-pixels-to-polygons-with-gdal-python
    # Open raster
    src_ds = gdal.Open(outVRT)


    ####################
    # Polygon Conversion
    # Set spatial reference
    srs = osr.SpatialReference()
    srs.ImportFromWkt(src_ds.GetProjection())

    # Prepare layerfile
    dst_layername = os.path.basename(outVRT).replace('.vrt', '')
    dst_layername = dst_layername.replace('_raster_mosaic', '')
    dst_layername = os.path.join(outDir, dst_layername)

    srcband = src_ds.GetRasterBand(1)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    dst_ds = drv.CreateDataSource(dst_layername+'.shp')
    dst_layer = dst_ds.CreateLayer(dst_layername, srs = srs, geom_type=ogr.wkbMultiPolygon)
    newField = ogr.FieldDefn('Class_ID', ogr.OFTInteger)
    dst_layer.CreateField(newField)
    gdal.Polygonize(srcband, None, dst_layer, 0, [], callback=None)

    newField = ogr.FieldDefn('Class', ogr.OFTString)
    newField.SetWidth(20)
    dst_layer.CreateField(newField)

    for feature in dst_layer:
        class_id = str(int(feature.GetField('Class_ID')))
        class_name = class_name_map.get(class_id, class_id)
        feature.SetField('Class', class_name)
        dst_layer.SetFeature(feature)

    # Calculate Area
    # https://gis.stackexchange.com/questions/169186/calculate-area-of-polygons-using-ogr-in-python-script
    # Create field to store area
    newField = ogr.FieldDefn('Area_m', ogr.OFTReal)
    newField.SetWidth(32)
    newField.SetPrecision(2)
    dst_layer.CreateField(newField)

    # Calculate Area
    for feature in dst_layer:
        geom = feature.GetGeometryRef()
        area = geom.GetArea()
        feature.SetField("Area_m", area)
        dst_layer.SetFeature(feature)

    # Delete NoData Polygon
    # https://gis.stackexchange.com/questions/254444/deleting-selected-features-from-vector-ogr-in-gdal-python
    layer = dst_ds.GetLayer()
    layer.SetAttributeFilter("Class_ID = 0")

    for feat in layer:
        layer.DeleteFeature(feat.GetFID())

    # # Delete by Area_m
    # layer.SetAttributeFilter(f"Area_m < {minPatchSize}")

    # for feat in layer:
    #     layer.DeleteFeature(feat.GetFID())


    dst_ds.SyncToDisk()

    # Remove any temporary files
    dst_ds=None    
    src_ds = None
    dst_layer = None

    os.remove(outVRT) # Remove vrt

    # Repair invalid geometries
    print("Repairing invalid geometries...")
    gdf = gpd.read_file(dst_layername+'.shp')
    gdf['geometry'] = gdf.geometry.buffer(0)
    gdf['geometry'] = gdf.geometry.make_valid()
    gdf.to_file(dst_layername+'.shp')

    if minPatchSize > 0:
        print(f"\nRemoving patches smaller than {minPatchSize} square meters...")
        # Remove small patches
        dissolve_small_patches(
            shp_path=dst_layername+'.shp',
            out_path=os.path.join(outDir, outName+'_dissolved.shp'),
            minPatchSize=minPatchSize,
            area_field='Area_m',
            max_iters=5
        )

        # Remove original shapefile
        for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
            file_path = dst_layername + ext
            if os.path.exists(file_path):
                os.remove(file_path)

    # Smooth results
    if minPatchSize > 0:
        gdf = gpd.read_file(os.path.join(outDir, outName+'_dissolved.shp'))

    else:
        gdf = gpd.read_file(dst_layername+'.shp')

    # Apply smoothing
    if smoothShp:
        print(f"\nSmoothing polygons with tolerance {smoothTol_m} meters...")
        
        # Use simplify_coverage to maintain shared boundaries
        gdf['geometry'] = gdf.geometry.simplify_coverage(tolerance=smoothTol_m)

        # Repair invalid geometries
        print("\tRepairing invalid geometries...")
        gdf['geometry'] = gdf.geometry.buffer(0)
        gdf['geometry'] = gdf.geometry.make_valid()

        # Explode multi-part geometries into single-part
        gdf = gdf.explode(index_parts=False).reset_index(drop=True)
        
        # # Remove narrow necks by applying a tiny negative then positive buffer
        # # This is much gentler than before to avoid creating gaps
        # print("\tSmoothing out narrow necks...")
        # tiny_buffer = smoothTol_m * 0.05  # Only 5% of smoothing tolerance
        # gdf['geometry'] = gdf.geometry.buffer(-tiny_buffer).buffer(tiny_buffer)
        
        # # Clean up after buffering
        # gdf['geometry'] = gdf.geometry.make_valid()
        # gdf = gdf[~gdf.geometry.is_empty]
        # gdf = gdf[gdf.geometry.is_valid].reset_index(drop=True)
        # gdf = gdf.explode(index_parts=False).reset_index(drop=True)

        gdf.to_file(os.path.join(outDir, outName+'_final.shp'))

        # Remove previous dissolved shapefile
        if minPatchSize > 0:
            for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
                file_path = os.path.join(outDir, outName+'_dissolved' + ext)
                if os.path.exists(file_path):
                    os.remove(file_path)

        # # Do another small patch removal pass after smoothing
        # print(f"\tRemoving patches smaller than {minPatchSize} square meters after smoothing...")
        # dissolve_small_patches(
        #     shp_path=os.path.join(outDir, outName+'_smoothed.shp'),
        #     out_path=os.path.join(outDir, outName+'_final.shp'),
        #     minPatchSize=minPatchSize,
        #     area_field='Area_m',
        #     max_iters=5
        # )

        # # Remove smoothed shapefile
        # for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
        #     file_path = os.path.join(outDir, outName+'_smoothed' + ext)
        #     if os.path.exists(file_path):
        #         os.remove(file_path)

    return

#========================================================
def maps2Shp_rf(map_files: list,
                outDir: str,
                outName: str,
                class_map: dict,
                minPatchSize: float=1.0,
                smoothShp: bool=False,
                smoothTol_m: float=0.25
                ):
    """
    Convert a list of georeferenced mask GeoTIFFs to a polygon shapefile.

    Works like maps2Shp but accepts a class_map dict (e.g. {"0": "background", "1": "SAV"})
    instead of a model config JSON file.  Intended for use with Roboflow-derived masks.
    """

    # Build a normalised str(int) -> str name mapping
    class_name_map = {str(int(k)): str(v) for k, v in class_map.items()}

    # Create vrt
    outVRT = create_vrt(imgsToMosaic=map_files, outDir=outDir, outName=outName, bands=[1])

    dst_layername = os.path.basename(outVRT).replace('.vrt', '')
    dst_layername = dst_layername.replace('_raster_mosaic', '')
    dst_layername = os.path.join(outDir, dst_layername)

    src_ds = gdal.Open(outVRT)
    srs = osr.SpatialReference()
    srs.ImportFromWkt(src_ds.GetProjection())

    srcband = src_ds.GetRasterBand(1)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    dst_ds = drv.CreateDataSource(dst_layername + '.shp')
    dst_layer = dst_ds.CreateLayer(dst_layername, srs=srs, geom_type=ogr.wkbMultiPolygon)

    newField = ogr.FieldDefn('Class_ID', ogr.OFTInteger)
    dst_layer.CreateField(newField)
    gdal.Polygonize(srcband, None, dst_layer, 0, [], callback=None)

    newField = ogr.FieldDefn('Class', ogr.OFTString)
    newField.SetWidth(50)
    dst_layer.CreateField(newField)

    for feature in dst_layer:
        class_id = str(int(feature.GetField('Class_ID')))
        class_name = class_name_map.get(class_id, class_id)
        feature.SetField('Class', class_name)
        dst_layer.SetFeature(feature)

    newField = ogr.FieldDefn('Area_m', ogr.OFTReal)
    newField.SetWidth(32)
    newField.SetPrecision(2)
    dst_layer.CreateField(newField)

    for feature in dst_layer:
        geom = feature.GetGeometryRef()
        area = geom.GetArea()
        feature.SetField('Area_m', area)
        dst_layer.SetFeature(feature)

    # Delete NoData (class 0) polygons
    layer = dst_ds.GetLayer()
    layer.SetAttributeFilter('Class_ID = 0')
    for feat in layer:
        layer.DeleteFeature(feat.GetFID())

    dst_ds.SyncToDisk()
    dst_ds = None
    src_ds = None
    dst_layer = None

    os.remove(outVRT)

    # Repair invalid geometries
    print('Repairing invalid geometries...')
    gdf = gpd.read_file(dst_layername + '.shp')
    gdf['geometry'] = gdf.geometry.buffer(0)
    gdf['geometry'] = gdf.geometry.make_valid()
    gdf.to_file(dst_layername + '.shp')

    if minPatchSize > 0:
        print(f'\nRemoving patches smaller than {minPatchSize} square meters...')
        dissolve_small_patches(
            shp_path=dst_layername + '.shp',
            out_path=os.path.join(outDir, outName + '_dissolved.shp'),
            minPatchSize=minPatchSize,
            area_field='Area_m',
            max_iters=5,
        )
        for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
            file_path = dst_layername + ext
            if os.path.exists(file_path):
                os.remove(file_path)

    if minPatchSize > 0:
        gdf = gpd.read_file(os.path.join(outDir, outName + '_dissolved.shp'))
    else:
        gdf = gpd.read_file(dst_layername + '.shp')

    if smoothShp:
        print(f'\nSmoothing polygons with tolerance {smoothTol_m} meters...')
        gdf['geometry'] = gdf.geometry.simplify_coverage(tolerance=smoothTol_m)
        gdf['geometry'] = gdf.geometry.buffer(0)
        gdf['geometry'] = gdf.geometry.make_valid()
        gdf = gdf.explode(index_parts=False).reset_index(drop=True)
        gdf.to_file(os.path.join(outDir, outName + '_final.shp'))
        if minPatchSize > 0:
            for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
                file_path = os.path.join(outDir, outName + '_dissolved' + ext)
                if os.path.exists(file_path):
                    os.remove(file_path)

    return

def dissolve_small_patches(
    shp_path: str,
    out_path: str,
    minPatchSize: float,
    area_field: str = "Area_m",
    max_iters: int = 5,
    touch_tol: float = 0.0,
    repair_invalid: bool = True,
):
    """
    Merge polygons smaller than minPatchSize into the largest touching/intersecting neighbor (any class).
    - touch_tol: buffer distance (in layer CRS units) to expand small polygons when searching for neighbors.
                 Use a small value (e.g., 0.1 or 1.0) to overcome tiny gaps.
    - repair_invalid: fix invalid geometries via buffer(0) before/while merging.
    """
    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        warnings.warn("Empty input.")
        gdf.to_file(out_path)
        return out_path

    if repair_invalid:
        # Fix invalid geometries up-front
        gdf["geometry"] = gdf.geometry.buffer(0)

    # Ensure area field exists
    if area_field not in gdf.columns:
        gdf[area_field] = gdf.geometry.area

    for _ in range(max_iters):
        # Recompute area after previous merges
        gdf[area_field] = gdf.geometry.area

        small_mask = gdf[area_field] < float(minPatchSize)
        if not small_mask.any():
            break

        # Build fresh spatial index this pass
        sindex = gdf.sindex
        changed = False
        to_drop = []

        # Iterate by label to avoid stale positions; we reset index only after the pass
        for idx in gdf.index[small_mask]:
            geom_small = gdf.at[idx, "geometry"]
            if geom_small is None or geom_small.is_empty:
                continue

            query_geom = geom_small if touch_tol <= 0 else geom_small.buffer(touch_tol)

            # GeoPandas sindex.query returns positional indices (iloc), convert to labels
            try:
                nbr_pos = list(sindex.query(query_geom, predicate="intersects"))
            except TypeError:
                nbr_pos = sindex.query(query_geom, predicate="intersects")
            # Positions -> labels
            nbr_labels = gdf.iloc[nbr_pos].index.tolist() if len(nbr_pos) else []
            nbr_labels = [j for j in nbr_labels if j != idx]

            if not nbr_labels:
                # No touching neighbor found; keep this small polygon
                continue

            # Pick neighbor with largest area_field
            best = max(nbr_labels, key=lambda j: gdf.at[j, area_field])
            geom_best = gdf.at[best, "geometry"]

            # Attempt merge; repair if needed
            try:
                merged = geom_best.union(geom_small)
            except Exception:
                if repair_invalid:
                    try:
                        merged = geom_best.buffer(0).union(geom_small.buffer(0))
                    except Exception:
                        continue
                else:
                    continue

            # Update receiver and mark donor for removal
            gdf.at[best, "geometry"] = merged
            changed = True
            to_drop.append(idx)

        if to_drop:
            gdf = gdf.drop(index=to_drop).reset_index(drop=True)

        if not changed:
            break  # nothing merged this pass

    # Repair invalid geometries
    print("\tRepairing invalid geometries...")
    gdf['geometry'] = gdf.geometry.buffer(0)
    gdf['geometry'] = gdf.geometry.make_valid()

    # Final area recompute and write
    gdf[area_field] = gdf.geometry.area
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gdf.to_file(out_path, driver="ESRI Shapefile")
    return out_path

#========================================================
def create_vrt(imgsToMosaic: list,
               outDir: str,
               outName: str,
               bands: list):


    resampleAlg = 'nearest'
    
    outVRT = os.path.join(outDir, outName+'.vrt')

    # First built a vrt
    vrt_options = gdal.BuildVRTOptions(resampleAlg=resampleAlg, bandList = bands)
    gdal.BuildVRT(outVRT, imgsToMosaic, options=vrt_options)

    return outVRT

#========================================================
def create_mask():


    return


#========================================================
def mask_to_coco_json(mask_path, image_info, categories_info, annotation_id_counter, simplify_tol=1.0):
    '''
    Convert a labeled mask to COCO segmentation annotations.

    All category polygons are extracted in a single polygonization pass and,
    if simplified, are simplified together with a coverage-aware simplifier so
    that boundaries shared between adjacent classes stay aligned. Simplifying
    each class's contours independently (previous approach via per-contour
    cv2.approxPolyDP) causes the shared edge to be simplified differently on
    each side, producing misaligned/crossing boundaries between neighboring
    class polygons.
    '''
    mask = np.array(Image.open(mask_path))
    annotations = []

    # Polygonize all foreground classes at once (pixel-space transform) so shared
    # edges between adjacent polygons come from the same source geometry.
    records = []
    for geom, value in rio_features.shapes(mask.astype(np.int32), mask=(mask != 0), transform=rio_Affine.identity()):
        value = int(value)
        if value not in categories_info:
            continue
        records.append({'category_id': value, 'geometry': shape(geom)})

    if not records:
        return annotations, annotation_id_counter

    gdf = gpd.GeoDataFrame(records, geometry='geometry')

    # Simplify all polygons together (coverage-aware) to preserve shared boundaries
    if simplify_tol and simplify_tol > 0:
        gdf['geometry'] = gdf.geometry.simplify_coverage(tolerance=simplify_tol)

    gdf['geometry'] = gdf.geometry.buffer(0)
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty or not hasattr(geom, 'exterior'):
            continue

        exterior = np.array(geom.exterior.coords)
        if exterior.shape[0] < 3:
            continue  # need at least 3 points for a polygon

        segmentation = exterior.flatten().tolist()
        minx, miny, maxx, maxy = geom.bounds
        bbox = [minx, miny, maxx - minx, maxy - miny]

        annotations.append({
            "id": annotation_id_counter,
            "image_id": image_info["id"],
            "category_id": int(row['category_id']),
            "segmentation": [segmentation], # COCO expects a list of polygons
            "area": geom.area,
            "bbox": bbox,
            "iscrowd": 0
        })
        annotation_id_counter += 1
    return annotations, annotation_id_counter

# ======================================================================
def addZero(chunk: int):
    # Determine leading zeros to match naming convention
    if chunk < 10:
        addZero = '0000'
    elif chunk < 100:
        addZero = '000'
    elif chunk < 1000:
        addZero = '00'
    elif chunk < 10000:
        addZero = '0'
    else:
        addZero = ''

    return addZero









# #========================================================
# def doMovWin_img_lbl(i: int, 
#                      movWin: gpd.GeoDataFrame, 
#                      lbl: str, 
#                      mosaic: str
#                      ):

#     mosaicName = os.path.basename(mosaic)

#     # Open the raster
#     sonRast = rio.open(mosaic)
#     maskRast = rio.open(lbl)

#     window_geom = movWin.geometry

#     # Get the bounds
#     window_bounds = window_geom.bounds

#     win_coords = ''
#     for b in window_bounds:
#         b = int(round(b, 0))

#         win_coords += str(b)+'_'

#     win_coords = win_coords[:-1]
    
#     try:
#         clipped_mosaic, clipped_transform = rio.mask(sonRast, [window_geom], crop=True)
#         clipped_mask, clipped_transform = rio.mask(maskRast, [window_geom], crop=True)

#         clipped_mosaic = clipped_mosaic[0, :, :]
#         clipped_mask = clipped_mask[0, :, :]

#         # Set 0 to 1 and 255 to 0
#         clipped_mask[clipped_mask == 0] = 1
#         clipped_mask[clipped_mask == 255] = 0

#         # Check if there is data in clipped mosaic
#         if np.any(clipped_mosaic > 0):
#             # There is data > 0 in the clipped mosaic
#             # Resize to target_size
#             clipped_raster_resized = resize(clipped_mosaic, target_size, preserve_range=True, anti_aliasing=True).astype('uint8')
#             clipped_mask_resized = resize(clipped_mask, target_size, preserve_range=True, anti_aliasing=True).astype('uint8')

#             # Calculate the percentage of non-zero pixels
#             non_zero_percentage = np.count_nonzero(clipped_raster_resized) / clipped_raster_resized.size

#             # Check if the cropped raster has any valid (non-zero) values
#             if clipped_raster_resized.any() and non_zero_percentage >= minArea_percent:
#                     # Recalculate the transform for the resized raster
#                 new_transform = rio.transform.from_bounds(
#                     window_bounds[0], window_bounds[1], window_bounds[2], window_bounds[3],
#                     target_size[1], target_size[0]
#                 )

#                 # Save the clipped raster and shapefile
#                 mosaicName = mosaicName.split('.tif')[0]
#                 if outName:
#                     fileName = f"{outName}_{mosaicName}_{windowSize[0]}m_{win_coords}"
#                 else:
#                     fileName = f"{mosaicName}_{windowSize[0]}m_{win_coords}"
#                 out_raster_path = os.path.join(outSonDir, f"{fileName}.png")
                
#                 with rio.open(
#                     out_raster_path,
#                     'w',
#                     driver='GTiff',
#                     height=clipped_raster_resized.shape[0],
#                     width=clipped_raster_resized.shape[1],
#                     count=1,
#                     dtype=clipped_raster_resized.dtype,
#                     crs=sonRast.crs,
#                     transform=new_transform,
#                 ) as dst:
#                     dst.write(clipped_raster_resized, 1)

#                 # Save the rasterized habitat map
#                 out_rasterized_path = os.path.join(outMaskDir, f"{fileName}.png")
#                 with rio.open(
#                     out_rasterized_path,
#                     'w',
#                     driver='GTiff',
#                     height=clipped_raster_resized.shape[0],
#                     width=clipped_raster_resized.shape[1],
#                     count=1,
#                     dtype=clipped_raster_resized.dtype,
#                     crs=sonRast.crs,
#                     transform=new_transform,
#                 ) as dst:
#                     dst.write(clipped_mask_resized, 1)

#                 # Get class count
#                 noData_cnt = np.sum(clipped_raster_resized == 0)
#                 sonData_cnt = np.sum(clipped_raster_resized > 0)
#                 fishData_cnt = np.sum(clipped_mask_resized == 1)
#                 noFishData_cnt = sonData_cnt - fishData_cnt

#                 # Store everythining in a dictionary
#                 sampleInfo = {'mosaic': mosaic,
#                                 'habitat': carp_mask,
#                                 'window_size': windowSize[0],
#                                 'x_min': window_bounds[0],
#                                 'y_min': window_bounds[1],
#                                 'x_max': window_bounds[2],
#                                 'y_max': window_bounds[3],
#                                 'fishGroup_cnt': fishData_cnt,
#                                 'noFishGroup_cnt': noFishData_cnt,
#                                 'noData_cnt': noData_cnt,
#                                 'total_pix': clipped_mask_resized.shape[0]*clipped_mask_resized.shape[1]}
                
#                 print(sampleInfo)
                
#                 # Make a plot
#                 img_f = out_raster_path
#                 lbl_f = out_rasterized_path

#                 img = imread(img_f)
#                 lbl = imread(lbl_f)

#                 plt.imshow(img, cmap='gray')

#                 #blue,red, yellow,green, etc
#                 class_label_colormap = ['#3366CC','#DC3912','#FF9900','#109618','#990099','#0099C6','#DD4477',
#                                         '#66AA00','#B82E2E', '#316395','#0d0887', '#46039f', '#7201a8',
#                                         '#9c179e', '#bd3786', '#d8576b', '#ed7953', '#fb9f3a', '#fdca26', '#f0f921']

#                 color_label = label_to_colors(lbl, img[:,:]==0,
#                                     alpha=128, colormap=class_label_colormap,
#                                         color_class_offset=0, do_alpha=False)

#                 plt.imshow(color_label,  alpha=0.5)

#                 file = os.path.basename(img_f)
#                 out_file = os.path.join(pltDir, file)


#                 plt.axis('off')
#                 plt.title(file)
#                 plt.savefig(out_file, dpi=200, bbox_inches='tight')
#                 plt.close('all')

#                 return sampleInfo                                


#             pass
#         else:
#             # No data > 0 in the clipped mosaic
#             pass

#     except:
#         pass
