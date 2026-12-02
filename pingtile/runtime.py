'''
Shared runtime preflight helpers for mapper packages.
'''

from __future__ import annotations

#########
# Imports
import os
import sys
from pathlib import Path


#=======================================================================
def _has_proj_db(path: Path) -> bool:
    '''True when the provided directory contains proj.db.'''
    return path.is_dir() and (path / 'proj.db').is_file()


#=======================================================================
def _candidate_prefixes() -> list[Path]:
    '''Collect likely environment prefixes that may include PROJ/GDAL data.'''
    prefixes: list[Path] = []

    for value in [
        os.environ.get('CONDA_PREFIX'),
        os.environ.get('VIRTUAL_ENV'),
        sys.prefix,
        sys.base_prefix,
    ]:
        if value:
            prefixes.append(Path(value))

    seen: set[str] = set()
    ordered: list[Path] = []
    for prefix in prefixes:
        key = str(prefix.resolve()) if prefix.exists() else str(prefix)
        if key not in seen:
            ordered.append(prefix)
            seen.add(key)

    return ordered


#=======================================================================
def configure_geo_data_paths() -> None:
    '''
    Ensure PROJ/GDAL lookup paths are set when available.

    This prevents runtime failures like:
    "PROJ: proj_create_from_database: Cannot find proj.db".
    '''
    proj_candidates: list[Path] = []
    env_proj = os.environ.get('PROJ_DATA') or os.environ.get('PROJ_LIB')
    if env_proj:
        proj_candidates.append(Path(env_proj))

    proj_data = next(
        (candidate for candidate in proj_candidates if _has_proj_db(candidate)),
        None,
    )

    if proj_data is None:
        try:
            from pyproj.datadir import get_data_dir  # type: ignore

            pyproj_data = get_data_dir()
            if pyproj_data:
                proj_candidates.append(Path(pyproj_data))
        except Exception:
            pass
        proj_data = next(
            (candidate for candidate in proj_candidates if _has_proj_db(candidate)),
            None,
        )

    if proj_data is None:
        for prefix in _candidate_prefixes():
            proj_candidates.extend(
                [
                    prefix / 'share' / 'proj',
                    prefix / 'Library' / 'share' / 'proj',
                ]
            )
        proj_data = next(
            (candidate for candidate in proj_candidates if _has_proj_db(candidate)),
            None,
        )

    if proj_data is None:
        try:
            import rasterio  # type: ignore

            rasterio_root = Path(rasterio.__file__).resolve().parent
            proj_candidates.extend(
                [
                    rasterio_root / 'proj_data',
                    rasterio_root / 'share' / 'proj',
                ]
            )
        except Exception:
            pass
        proj_data = next(
            (candidate for candidate in proj_candidates if _has_proj_db(candidate)),
            None,
        )

    if proj_data is not None:
        resolved = str(proj_data.resolve())
        os.environ['PROJ_DATA'] = resolved
        os.environ['PROJ_LIB'] = resolved

    if 'GDAL_DATA' not in os.environ:
        for prefix in _candidate_prefixes():
            for candidate in [
                prefix / 'share' / 'gdal',
                prefix / 'Library' / 'share' / 'gdal',
            ]:
                if candidate.is_dir():
                    os.environ['GDAL_DATA'] = str(candidate.resolve())
                    break
            if 'GDAL_DATA' in os.environ:
                break

    if 'GDAL_DATA' not in os.environ:
        try:
            import rasterio  # type: ignore

            rasterio_gdal_data = Path(rasterio.__file__).resolve().parent / 'gdal_data'
            if rasterio_gdal_data.is_dir():
                os.environ['GDAL_DATA'] = str(rasterio_gdal_data.resolve())
        except Exception:
            pass


#=======================================================================
def prepare_windows_torch_runtime(preload_torch: bool = True):
    '''
    Configure Windows torch runtime paths and optionally preload torch.
    '''
    if os.name != 'nt':
        return

    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

    torch_lib_dir = os.path.join(sys.prefix, 'Lib', 'site-packages', 'torch', 'lib')
    if os.path.isdir(torch_lib_dir):
        os.environ['PATH'] = torch_lib_dir + os.pathsep + os.environ.get('PATH', '')
        try:
            os.add_dll_directory(torch_lib_dir)
        except Exception:
            pass

    if preload_torch:
        import torch  # noqa: F401


#=======================================================================
def prepare_windows_geo_runtime():
    '''
    Configure GDAL/PROJ environment variables on Windows.
    '''
    if os.name != 'nt':
        return

    configure_geo_data_paths()


#=======================================================================
def prepare_windows_mapper_runtime(preload_torch: bool = True):
    '''
    Configure both torch and geospatial runtime settings for mapper apps.
    '''
    prepare_windows_torch_runtime(preload_torch=preload_torch)
    prepare_windows_geo_runtime()
