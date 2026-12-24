"""Quantities that describe the state of a network."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from .network import Network


def order_parameter(phase: Tensor) -> Tensor:
    """How synchronized the oscillators are: one if they are together, and close to zero if not.

    Examples
    --------
    >>> order_parameter(torch.tensor([0.5, 0.5, 0.5]))
    tensor(1.)
    """
    return torch.polar(torch.ones_like(phase), phase).mean(-1).abs()


def disagreement(state: Tensor, network: Any) -> Tensor:
    """Fraction of the links that join different states.

    Examples
    --------
    >>> import networkx as nx
    >>> disagreement(torch.tensor([True, True, False]), nx.path_graph(3))
    tensor(0.5000, dtype=torch.float64)
    """
    links = Network(network).to(state.device, torch.float64)
    return (state[..., links.source] != state[..., links.target]).double().mean(-1)


def overlap(state: Tensor, pattern: Any) -> Tensor:
    """How well a network remembers a pattern: one is perfect, and zero is nothing.

    Examples
    --------
    >>> overlap(torch.tensor([True, True, False, False]), [1, 1, 1, 0])
    tensor(0.5000, dtype=torch.float64)
    """
    target = torch.as_tensor(pattern).to(state.device).double()
    return ((2 * state.double() - 1) * (2 * target - 1)).mean(-1)


def memory(patterns: Any) -> Network:
    """Make the network that remembers some patterns, for `Hopfield`.

    Parameters
    ----------
    patterns
        Zeros and ones, with a pattern in each row.

    Examples
    --------
    >>> from netdyn import Hopfield, simulate
    >>> letters = [[1, 1, 1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 1, 0, 1, 0]]
    >>> damaged = [1, 1, 1, 0, 0, 0, 0, 0]
    >>> run = simulate(Hopfield(), memory(letters), time=20, start=damaged, seed=1)
    >>> run["state"][-1].int().tolist()
    [1, 1, 1, 1, 0, 0, 0, 0]
    """
    values = patterns if isinstance(patterns, Tensor) else torch.from_numpy(np.array(patterns))
    spins = 2 * values.double() - 1
    spins = spins.reshape(-1, spins.shape[-1])
    if not bool((spins.abs() == 1).all()):
        raise ValueError("the patterns must have zeros and ones")
    links = spins.T @ spins / spins.shape[1]
    return Network(links.fill_diagonal_(0))
