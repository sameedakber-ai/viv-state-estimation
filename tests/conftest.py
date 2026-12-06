import numpy as np
import pytest
import torch

from toys import pbdw_toy


@pytest.fixture(scope="session")
def toy_space():
    st = pbdw_toy.ToySettings(n_grid=21, sigma=0.04)
    S = pbdw_toy.space(st)
    rng = np.random.default_rng(0)
    U = pbdw_toy.solution(S, st, pbdw_toy.sample(st, 60, rng))
    return st, S, U


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(1)
