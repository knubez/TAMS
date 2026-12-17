import pytest

import tams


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
