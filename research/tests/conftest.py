import pytest
from samples import default_config


@pytest.fixture
def config():
    return default_config()
