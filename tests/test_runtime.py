import os
import sys
import types

from pingtile.runtime import configure_geo_data_paths


def test_configure_geo_data_paths_uses_environment_prefixes(monkeypatch, tmp_path):
    prefix = tmp_path / "prefix"
    proj_dir = prefix / "share" / "proj"
    gdal_dir = prefix / "share" / "gdal"
    proj_dir.mkdir(parents=True)
    gdal_dir.mkdir(parents=True)
    (proj_dir / "proj.db").touch()

    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    monkeypatch.delenv("PROJ_DATA", raising=False)
    monkeypatch.delenv("PROJ_LIB", raising=False)
    monkeypatch.delenv("GDAL_DATA", raising=False)

    pyproj_datadir = types.ModuleType("pyproj.datadir")
    setattr(pyproj_datadir, "get_data_dir", lambda: None)
    pyproj = types.ModuleType("pyproj")
    setattr(pyproj, "datadir", pyproj_datadir)
    monkeypatch.setitem(sys.modules, "pyproj", pyproj)
    monkeypatch.setitem(sys.modules, "pyproj.datadir", pyproj_datadir)

    configure_geo_data_paths()

    assert os.environ["PROJ_DATA"] == str(proj_dir.resolve())
    assert os.environ["PROJ_LIB"] == str(proj_dir.resolve())
    assert os.environ["GDAL_DATA"] == str(gdal_dir.resolve())
