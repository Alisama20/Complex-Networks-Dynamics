"""Networks: nodes, and links with a strength."""

from __future__ import annotations

from collections.abc import Hashable
from functools import cached_property
from typing import Any

import networkx as nx
import numpy as np
import torch
from scipy import sparse
from torch import Tensor


class Network:
    """Nodes that act on each other through links.

    Every function of the package that needs a network also accepts what this class accepts, so
    most of the time there is no need to use it.

    Parameters
    ----------
    links
        A graph of NetworkX, a square matrix (NumPy, SciPy or PyTorch) or another `Network`.
        In a matrix, ``links[i, j]`` is the strength of the link from ``j`` to ``i``. In a graph
        without directions each link acts in both, and its strength is the attribute ``weight``,
        or one.

    Attributes
    ----------
    size : int
        Number of nodes.
    nodes : list
        Names of the nodes, in the order of the results.
    source, target, weight : torch.Tensor
        First node, second node and strength of each link.

    Examples
    --------
    >>> import networkx as nx
    >>> network = Network(nx.star_graph(3))
    >>> network
    Network(4 nodes, 6 links)
    >>> network.strength
    tensor([3., 1., 1., 1.], dtype=torch.float64)
    """

    size: int
    nodes: list[Hashable]
    source: Tensor
    target: Tensor
    weight: Tensor

    def __init__(self, links: Any) -> None:
        nodes: list[Hashable] | None = None
        if isinstance(links, Network):
            self.__dict__.update(links.__dict__)
            return
        if isinstance(links, nx.Graph):
            nodes = list(links)
            links = nx.to_scipy_sparse_array(links, format="coo", dtype=float).T
        if sparse.issparse(links):
            matrix = sparse.coo_array(links)
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
            index = torch.from_numpy(np.stack([matrix.row, matrix.col]).astype(np.int64))
            weight = torch.from_numpy(matrix.data.astype(float))
        else:
            # A tensor keeps its gradient.
            dense = links if isinstance(links, Tensor) else torch.from_numpy(np.array(links, float))
            index = dense.detach().nonzero().T
            weight = dense[*index] if dense.ndim == 2 else dense
            matrix = dense
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"the matrix of links must be square, not {tuple(matrix.shape)}")
        if not weight.isfinite().all():
            raise ValueError("the strength of a link is not a finite number")
        self.size = int(matrix.shape[0])
        self.nodes = list(range(self.size)) if nodes is None else nodes
        self.target, self.source = index
        self.weight = weight

    def __repr__(self) -> str:
        """Return the numbers of nodes and links."""
        return f"Network({self.size} nodes, {len(self.weight)} links)"

    @property
    def strength(self) -> Tensor:
        """Sum of the strengths of the links that arrive at each node."""
        return self.collect(self.weight)

    @property
    def matrix(self) -> Tensor:
        """Dense matrix of the links."""
        empty = self.weight.new_zeros(self.size, self.size)
        return empty.index_put((self.target, self.source), self.weight)

    def collect(self, values: Tensor) -> Tensor:
        """Sum the values of the links that arrive at each node."""
        total = values.new_zeros(*values.shape[:-1], self.size)
        return total.index_add(-1, self.target, values)

    def to(self, device: torch.device | str | None, dtype: torch.dtype) -> Network:
        """Copy the network to a device, such as a graphics card."""
        copy = Network(self)
        copy.__dict__.pop("dense", None)
        copy.source, copy.target = self.source.to(device), self.target.to(device)
        copy.weight = self.weight.to(device, dtype)
        return copy

    @cached_property
    def dense(self) -> Tensor | None:
        """The matrix if it has few zeros, because then it is faster than the list of links."""
        return self.matrix if 4 * len(self.weight) > self.size**2 else None
