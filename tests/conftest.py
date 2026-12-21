import pyproj
import pytest
from packaging.version import Version

import tams

# PROJ >= 9.8 (Mar 2026) implements ellipsoidal Equidistant Cylindrical (EPSG:1028) for EPSG:32663
# (https://github.com/OSGeo/PROJ/pull/4656), where y is the WGS 84 meridional arc
# rather than spherical R * lat.
PROJ_HAS_ELLIPSOIDAL_EQC = Version(pyproj.proj_version_str) >= Version("9.8.0")


@pytest.fixture
def proj_has_ellipsoidal_eqc() -> bool:
    """Whether the installed PROJ uses ellipsoidal Equidistant Cylindrical for EPSG:32663."""
    return PROJ_HAS_ELLIPSOIDAL_EQC


@pytest.fixture
def msg_tb0():
    """Tb from first time of the ``msg-tb`` example dataset."""
    return tams.data.open_example("msg-tb")["tb"].isel(time=0).load()


@pytest.fixture
def mpas():
    """MPAS regridded example dataset."""
    return tams.data.open_example("mpas-regridded")


@pytest.fixture
def mpas_identify():
    """Pre-identified CEs from the ``mpas-regridded`` example dataset."""
    return tams.data.load_example("mpas-regridded-identify")
