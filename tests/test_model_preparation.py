import builtins
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from unittest.mock import MagicMock, patch

from pingtile import model_preparation, runtime


class ModelPreparationTests(unittest.TestCase):
    def test_importing_shared_workflow_does_not_load_native_stacks(self):
        script = (
            "import sys; from pingtile.mapper_workflow import run_mapper_workflow; "
            "assert 'torch' not in sys.modules; assert 'rasterio' not in sys.modules"
        )
        subprocess.run([sys.executable, '-c', script], check=True)

    def test_torch_model_preloads_before_geo_setup(self):
        events = []
        with tempfile.TemporaryDirectory() as model_dir:
            with open(os.path.join(model_dir, 'model.safetensors'), 'wb'):
                pass
            with patch.object(model_preparation, 'prepare_windows_torch_runtime',
                              side_effect=lambda **kwargs: events.append('torch')), \
                 patch.object(model_preparation, 'configure_geo_data_paths',
                              side_effect=lambda: events.append('geo')):
                model_preparation.prepare_mapper_model(model_dir, 'Example')
        self.assertEqual(events, ['torch', 'geo'])

    def test_tensorflow_model_does_not_preload_torch(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with open(os.path.join(model_dir, 'weights.h5'), 'wb'):
                pass
            with patch.object(model_preparation, 'prepare_windows_torch_runtime') as preload, \
                 patch.object(model_preparation, 'configure_geo_data_paths') as configure:
                model_preparation.prepare_mapper_model(model_dir, 'Example')
        preload.assert_not_called()
        configure.assert_called_once()

    def test_downloaded_model_determines_backend(self):
        events = []
        with tempfile.TemporaryDirectory() as model_dir:
            def download(path, repo):
                events.append('download')
                with open(os.path.join(path, 'model.safetensors'), 'wb'):
                    pass

            with patch.object(model_preparation, 'download_model_if_needed', side_effect=download), \
                 patch.object(model_preparation, 'prepare_windows_torch_runtime',
                              side_effect=lambda **kwargs: events.append('torch')), \
                 patch.object(model_preparation, 'configure_geo_data_paths',
                              side_effect=lambda: events.append('geo')):
                model_preparation.prepare_mapper_model(model_dir, 'Example')
        self.assertEqual(events, ['download', 'torch', 'geo'])

    def test_downloaded_archive_is_prepared_before_backend_selection(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as bundle:
            bundle.writestr('model.safetensors', b'weights')
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [archive.getvalue()]

        with tempfile.TemporaryDirectory() as work:
            model_dir = os.path.join(work, 'model')
            with patch.object(model_preparation.requests, 'get', return_value=response) as get, \
                 patch.object(model_preparation, 'prepare_windows_torch_runtime') as preload, \
                 patch.object(model_preparation, 'configure_geo_data_paths'):
                model_preparation.prepare_mapper_model(model_dir, 'Example')
            self.assertTrue(os.path.isfile(os.path.join(model_dir, 'model.safetensors')))
            self.assertFalse(os.path.exists(model_dir + '.zip'))
            get.assert_called_once()
            preload.assert_called_once_with(preload_torch=True)

    def test_torch_failure_stops_before_geo_setup(self):
        with tempfile.TemporaryDirectory() as model_dir:
            with open(os.path.join(model_dir, 'model.safetensors'), 'wb'):
                pass
            with patch.object(model_preparation, 'prepare_windows_torch_runtime',
                              side_effect=OSError('DLL load failed')), \
                 patch.object(model_preparation, 'configure_geo_data_paths') as configure:
                with self.assertRaisesRegex(OSError, 'DLL load failed'):
                    model_preparation.prepare_mapper_model(model_dir, 'Example')
            configure.assert_not_called()

    def test_windows_torch_import_failure_is_not_suppressed(self):
        fake_os = types.SimpleNamespace(
            name='nt', environ={}, path=os.path, pathsep=os.pathsep,
            add_dll_directory=lambda path: None,
        )
        original_import = builtins.__import__

        def fail_torch(name, *args, **kwargs):
            if name == 'torch':
                raise OSError('DLL load failed')
            return original_import(name, *args, **kwargs)

        with patch.object(runtime, 'os', fake_os), \
             patch('builtins.__import__', side_effect=fail_torch):
            with self.assertRaisesRegex(OSError, 'DLL load failed'):
                runtime.prepare_windows_torch_runtime()

    def test_failed_preflight_preserves_existing_output(self):
        from pingtile import mapper_workflow

        with tempfile.TemporaryDirectory() as work:
            output = os.path.join(work, 'output')
            os.mkdir(output)
            marker = os.path.join(output, 'keep.txt')
            with open(marker, 'w') as f:
                f.write('keep')
            with patch.object(mapper_workflow, 'prepare_mapper_model',
                              side_effect=OSError('DLL load failed')):
                with self.assertRaisesRegex(OSError, 'DLL load failed'):
                    mapper_workflow.run_mapper_workflow(
                        mapper_name='test', releases_repo='test', inDir=work,
                        outDirTop=work, modelDir=work, projName='output',
                        mapRast=False, mapShp=False, epsg=32615,
                        windowSize_m=(24, 24), window_stride=6,
                        minArea_percent=0.75, threadCnt=1,
                        mosaicFileType='.tif', predBatchSize=1,
                    )
            self.assertTrue(os.path.isfile(marker))


if __name__ == '__main__':
    unittest.main()
