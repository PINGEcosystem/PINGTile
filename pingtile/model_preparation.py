'''Prepare mapper models before loading geospatial native libraries.'''

import os
import zipfile

import requests

from pingtile.runtime import configure_geo_data_paths, prepare_windows_torch_runtime


def download_model_if_needed(modelDir: str, releases_repo: str):
    '''Download and extract model artifacts if the directory is missing or empty.'''
    if os.path.exists(modelDir) and len(os.listdir(modelDir)) > 0:
        return

    os.makedirs(modelDir, exist_ok=True)

    seg_model = os.path.basename(modelDir)
    url = f'https://github.com/PINGEcosystem/{releases_repo}/releases/download/models/{seg_model}.zip'
    print(f'\n\nDownloading segmentation models (v1.0): {url}')

    filename = modelDir + '.zip'
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(filename, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

        if not zipfile.is_zipfile(filename):
            with open(filename, 'rb') as fh:
                head = fh.read(512).decode('utf-8', errors='replace')
            os.remove(filename)
            raise RuntimeError(f"Downloaded file is not a zip file. Server response starts with: {head!r}")

        with zipfile.ZipFile(filename, 'r') as z_fp:
            z_fp.extractall(modelDir)

        os.remove(filename)
        print('Model download and extraction success!')

    except requests.RequestException as e:
        if os.path.exists(filename):
            os.remove(filename)
        raise RuntimeError(f"Failed to download model from {url}: {e}") from e
    except zipfile.BadZipFile as e:
        if os.path.exists(filename):
            os.remove(filename)
        raise RuntimeError('Downloaded model archive is corrupted or not a zip file.') from e


def prepare_mapper_model(modelDir: str, releases_repo: str):
    '''Load Windows torch for torch models before geospatial dependencies.'''
    download_model_if_needed(modelDir, releases_repo)
    if os.path.exists(os.path.join(modelDir, 'model.safetensors')):
        prepare_windows_torch_runtime(preload_torch=True)
    configure_geo_data_paths()
