import pytest
from language_model_lab.training import seed_everything


@pytest.fixture(autouse=True)
def deterministic_cpu():
    seed_everything(123, threads=1)
