"""Shared settings of the tests: float64 in JAX, strict statistical checks, and cached tables.

Markers: `slow` (minutes on a laptop CPU; run with --runslow) and `gpu` (a full run of the deep learning method; run
with --rungpu, on a GPU)."""
import os

os.environ.setdefault("DEEPIO_STRICT", "1")

import jax                                     # noqa: E402
import pytest                                  # noqa: E402

jax.config.update("jax_enable_x64", True)

from deepio import conventional as C, data, params as P   # noqa: E402


@pytest.fixture(scope="session")
def par():
    return P.params()


@pytest.fixture(scope="session")
def table4(par):
    return C.make_table(4, par)


@pytest.fixture(scope="session")
def exact4():
    return data.load_solution(4)


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="run the tests marked slow")
    parser.addoption("--rungpu", action="store_true", default=False, help="run the tests marked gpu")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: minutes on a laptop CPU (run with --runslow)")
    config.addinivalue_line("markers", "gpu: a full run of the deep learning method (run with --rungpu)")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(pytest.mark.skip(reason="slow: run with --runslow"))
        if "gpu" in item.keywords and not config.getoption("--rungpu"):
            item.add_marker(pytest.mark.skip(reason="gpu: run with --rungpu"))


@pytest.fixture(scope="session")
def mu4(exact4):
    from deepio import accuracy
    return accuracy.firm_periods(exact4)
