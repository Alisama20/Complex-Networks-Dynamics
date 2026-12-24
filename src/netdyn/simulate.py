"""Simulations and equilibrium of a model on a network."""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torchdiffeq import odeint

from .models import Flow, Model, Switch
from .network import Network


@dataclass(frozen=True)
class Run:
    """Result of a simulation.

    ``run["v"]`` is the variable ``v`` of the model. Its first index is the time and the last one
    the node. If there are several runs, they are in the middle.
    """

    time: Tensor
    states: dict[str, Tensor]

    def __getitem__(self, variable: str) -> Tensor:
        """Return a variable."""
        return self.states[variable]

    @property
    def last(self) -> dict[str, Tensor]:
        """State at the end. Another simulation can start from it."""
        return {name: values[-1] for name, values in self.states.items()}


def simulate(
    model: Model,
    network: Any,
    time: float | Sequence[float] | np.ndarray[Any, Any] | Tensor,
    *,
    start: Any = None,
    runs: int | None = None,
    step: float = 0.1,
    tolerance: float = 1e-6,
    seed: int | None = None,
    device: torch.device | str | None = None,
) -> Run:
    """Simulate a model on a network.

    Parameters
    ----------
    model
        One of the package, or yours from `Flow` or `Switch`.
    network
        What `Network` accepts, such as a graph of NetworkX or a matrix.
    time
        Times of the results, from the start. A number means 201 times from zero to it.
    start
        State at the beginning: a dictionary with the variables, or only the values if the model
        has one variable. The values are a number for all the nodes, one for each node, or one for
        each run and node. In a `Switch`, a number between zero and one is the probability of the
        state one. By default the model chooses.
    runs
        Number of simulations at the same time, each one with its own random numbers.
    step
        Only for `Switch`. The error falls with its square, and there is no error in the
        equilibrium of `Hopfield`.
    tolerance
        Only for `Flow`. Relative error of each step of the solver.
    seed
        For the same random numbers in another simulation.
    device
        Such as ``"cuda"``, for a graphics card.

    Returns
    -------
    Run
        If the parameters of a `Flow` or the links need a gradient, the result has it.

    Examples
    --------
    An infection in a network of 1000 people, 20 times:

    >>> import networkx as nx
    >>> from netdyn import Epidemic
    >>> people = nx.barabasi_albert_graph(1000, 3, seed=1)
    >>> run = simulate(Epidemic(infection=0.5), people, time=20, start=0.01, runs=20, seed=1)
    >>> run["state"].shape
    torch.Size([201, 20, 1000])
    >>> bool(run["state"][-1].double().mean() > 0.6)
    True
    """
    network = Network(network)
    times = torch.as_tensor(time, dtype=torch.float64).detach().cpu()
    if times.ndim == 0:
        times = torch.linspace(0, float(times), 201, dtype=torch.float64)
    if len(times) == 0 or times[0] < 0 or bool((times.diff() <= 0).any()):
        raise ValueError("the times must be positive and increase")
    if not isinstance(model, Flow | Switch):
        raise TypeError("the model must be a Flow or a Switch")
    if step <= 0 or tolerance <= 0:
        raise ValueError("the step and the tolerance must be positive")
    generator = torch.Generator()
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    shape = (network.size,) if runs is None else (runs, network.size)
    state = _start(model, start, shape, generator)
    if isinstance(model, Flow):
        # The processors of Apple have no numbers of 64 bits.
        kind = torch.float32 if torch.device(device or "cpu").type == "mps" else torch.float64
        network, model = network.to(device, kind), model.to(device, kind)
        found = _flow(model, network, state.to(device, kind), times, tolerance)
    else:
        found = _switch(model, network, state, times, step, generator, device)
    return Run(
        times.to(found.device, found.dtype if found.is_floating_point() else None),
        dict(zip(model.variables, found.unbind(1), strict=True)),
    )


def _start(model: Model, start: Any, shape: tuple[int, ...], generator: torch.Generator) -> Tensor:
    """State at the beginning, with the variables in the first index."""
    values = model.initial(shape, generator)
    if start is not None:
        if not isinstance(start, Mapping):
            if len(model.variables) > 1:
                raise ValueError(f"the start needs a dictionary with {', '.join(model.variables)}")
            start = {model.variables[0]: start}
        if unknown := set(start) - set(model.variables):
            raise ValueError(f"the model has no variable {', '.join(sorted(unknown))}")
        values = tuple(
            start.get(name, value) for name, value in zip(model.variables, values, strict=True)
        )
    found = []
    for value in values:
        tensor = torch.as_tensor(value, dtype=torch.float64).cpu()
        try:
            wide = tensor.expand(shape)
        except RuntimeError:
            message = f"the start has the shape {tuple(tensor.shape)} and the nodes {shape}"
            raise ValueError(message) from None
        if isinstance(model, Switch):
            if tensor.min() < 0 or tensor.max() > 1:
                raise ValueError("the start of a Switch must be between zero and one")
            wide = (torch.rand(shape, generator=generator, dtype=torch.float64) < wide).double()
        found.append(wide)
    return torch.stack(found)


def _rate(model: Flow, network: Network, state: Tensor) -> Tensor:
    """Rate of change of the state."""
    signal = state[0]
    if network.dense is None:
        messages = model.link(signal[..., network.target], signal[..., network.source])
        total = network.collect(network.weight * messages)
    else:
        messages = model.link(signal[..., :, None], signal[..., None, :])
        total = (network.dense * messages).sum(-1)
    return _node(model, *state.unbind(), total)


def _node(model: Flow, *values: Tensor) -> Tensor:
    """Rates of the variables, with the same shape also if one is a number."""
    rates = model.node(*values)
    rates = rates if isinstance(rates, tuple) else (rates,)
    return torch.stack([torch.as_tensor(rate).to(values[0]).expand_as(values[0]) for rate in rates])


def _flow(model: Flow, network: Network, state: Tensor, times: Tensor, tolerance: float) -> Tensor:
    """Solve the equations with a Runge-Kutta method of order five that chooses its steps."""
    grid = times.to(state.device, state.dtype)
    late = bool(grid[0] > 0)
    if late:
        grid = torch.cat([grid.new_zeros(1), grid])
    if len(grid) == 1:
        return state[None]
    found: Tensor = odeint(
        lambda _, now: _rate(model, network, now),
        state,
        grid,
        rtol=tolerance,
        atol=tolerance / 100,
        method="dopri5",
    )
    return found[1:] if late else found


@dataclass(frozen=True, eq=False)
class _Block:
    """Nodes without links between them, with their model and the links that arrive."""

    model: Switch
    nodes: Tensor
    matrix: Tensor
    strength: Tensor


def _blocks(model: Switch, network: Network, device: Any = None) -> list[_Block]:
    """Divide the nodes in blocks without links inside."""
    if bool((network.source == network.target).any()):
        raise ValueError("in a Switch a node cannot have a link to itself")
    color = _colors(network)
    model = model.to(device, torch.float32)
    place = torch.empty(network.size, dtype=torch.long)
    blocks = []
    for number in range(int(color.max()) + 1):
        nodes = (color == number).nonzero()[:, 0]
        place[nodes] = torch.arange(len(nodes))
        links = color[network.target] == number
        index = torch.stack([place[network.target[links]], network.source[links]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # this format is new in PyTorch
            matrix = torch.sparse_coo_tensor(
                index, network.weight[links].float(), (len(nodes), network.size)
            ).to_sparse_csr()
        nodes = nodes.to(device)
        strength = network.strength.float().to(device)[nodes]
        blocks.append(_Block(model.at(nodes, network.size), nodes, matrix.to(device), strength))
    return blocks


def _colors(network: Network) -> Tensor:
    """Give a number to each node, with different ones at the ends of a link.

    Each number goes to nodes until no other can have it. In every round it goes to the ones that
    come before all their neighbours, and the nodes with more links come first.
    """
    size = network.size
    if network.dense is not None:
        return torch.arange(size)  # with so many links there is little to win
    one = torch.cat([network.source, network.target]).cpu()
    two = torch.cat([network.target, network.source]).cpu()
    turn = torch.empty(size, dtype=torch.long)
    turn[torch.bincount(one, minlength=size).argsort(stable=True)] = torch.arange(1, size + 1)
    color = torch.full((size,), -1)
    number = 0
    while (free := color < 0).any():
        links = free[one] & free[two]
        one, two = one[links], two[links]
        near, far = one, two
        while free.any():
            best = torch.zeros(size, dtype=torch.long).scatter_reduce_(0, far, turn[near], "amax")
            chosen = free & (turn > best)
            color[chosen] = number
            free &= ~chosen
            free[far[chosen[near]]] = False
            links = free[near] & free[far]
            near, far = near[links], far[links]
        number += 1
    return color


def _schedule(blocks: list[_Block], steps: int, step: float) -> Iterator[tuple[_Block, float]]:
    """Order of the blocks, and how long each one changes while the others wait.

    Each step goes through the blocks and then back, so its error is of third order. If a block
    comes twice, it changes once for the double time, which is the same.
    """
    order = itertools.chain.from_iterable(([*blocks, *reversed(blocks)]) for _ in range(steps))
    for block, group in itertools.groupby(order, key=id):
        del block
        same = list(group)
        yield same[0], step / 2 * len(same)


def _chance(block: _Block, state: Tensor, duration: float) -> Tensor:
    """Probability of the state one after some time in which only this block changes.

    The state has the nodes in the first index, and the result in the last one.
    """
    total = (block.matrix @ state).T
    up, down = (
        torch.as_tensor(rate).to(total).expand_as(total)
        for rate in block.model.rates(total, block.strength)
    )
    speed = up + down
    end = up / torch.where(speed > 0, speed, 1)
    return end + (state[block.nodes].T - end) * torch.exp(-speed * duration)


def _switch(
    model: Switch,
    network: Network,
    start: Tensor,
    times: Tensor,
    step: float,
    seeds: torch.Generator,
    device: torch.device | str | None,
) -> Tensor:
    """Change the nodes at random, one block after another."""
    blocks = _blocks(model, network, device)
    generator = torch.Generator(device or "cpu")
    generator.manual_seed(int(torch.randint(2**62, (), generator=seeds)))
    state = start[0].float().reshape(-1, network.size).T.contiguous().to(device)
    found = []
    now = 0.0
    for time in times.tolist():
        steps = math.ceil((time - now) / step - 1e-9)
        for block, duration in _schedule(blocks, steps, (time - now) / max(steps, 1)):
            chance = _chance(block, state, duration)
            random = torch.rand(chance.shape, generator=generator, device=chance.device)
            state[block.nodes] = (random < chance).T.float()
        found.append(state.T.reshape(start[0].shape) > 0.5)
        now = time
    return torch.stack(found)[:, None]


@dataclass(frozen=True)
class Equilibrium:
    """State that does not change.

    Attributes
    ----------
    state : dict
        Values of each variable.
    eigenvalues : torch.Tensor
        How the small disturbances grow, with the fastest first. The real part is the rate, and
        the imaginary part the angular frequency.
    """

    state: dict[str, Tensor]
    eigenvalues: Tensor

    @property
    def stable(self) -> bool:
        """Whether all the small disturbances disappear.

        A turn of all the phases of `Kuramoto` or `PowerGrid` neither grows nor disappears, and it
        does not count.
        """
        scale = 1e-7 * (1 + float(self.eigenvalues.abs().max()))
        return bool((self.eigenvalues.real < scale).all())


def equilibrium(model: Flow, network: Any, start: Any = None) -> Equilibrium:
    """Find a state that does not change, and whether it is stable.

    The search begins at the start, and it gives an unstable state only if it finds no stable one.
    A network can have several stable states, and also one that is stable next to a movement that
    never ends, so a simulation from the same start can finish in another place.

    Parameters
    ----------
    model
        A `Flow` of the package, or yours.
    network
        What `Network` accepts. The time grows with the cube of the number of nodes, and 1000 are
        some seconds.
    start
        As in `simulate`.

    Raises
    ------
    RuntimeError
        If the search does not find a state.

    Examples
    --------
    A neuron fires again and again if its current is more than 0.331:

    >>> import numpy as np
    >>> from netdyn import FitzHughNagumo
    >>> [equilibrium(FitzHughNagumo(current), np.zeros((1, 1))).stable for current in (0.3, 0.4)]
    [True, False]
    """
    if not isinstance(model, Flow):
        raise TypeError("only a Flow has an equilibrium")
    network = Network(network).to(None, torch.float64)
    model = model.to(None, torch.float64)
    state = _start(model, start, (network.size,), torch.Generator().manual_seed(0))
    unit = torch.eye(state.numel(), dtype=torch.float64)
    found = None
    # Implicit steps that grow until they are the ones of the method of Newton. The first attempt
    # stays close to the simulation, and the last one is only Newton.
    for first in (0.1, 3, 100, 1e12):
        now, step = state, first
        rate = _rate(model, network, now)
        for _ in range(100):
            slope = _slope(model, network, now)
            largest = (1 + float(slope.abs().max())) * (1 + float(now.abs().max()))
            if rate.abs().max() < 1e-11 * largest:
                values = torch.linalg.eigvals(slope)
                values = values[values.real.argsort(descending=True)]
                found = Equilibrium(dict(zip(model.variables, now.unbind(), strict=True)), values)
                break
            move, failed = torch.linalg.solve_ex(unit / step - slope, rate.flatten())
            now = now + move.reshape(now.shape)
            before, rate = rate, _rate(model, network, now)
            if failed or not rate.isfinite().all():
                break
            step = min(step * float((before.norm() / rate.norm()).clamp(0.5, 10)), 1e12)
        if found and found.stable:
            break
    if found is None:
        raise RuntimeError("the search did not find an equilibrium; try another start")
    return found


def _slope(model: Flow, network: Network, state: Tensor) -> Tensor:
    """Matrix of the derivatives of the rates, from the ones of a node and of a link."""
    variables, size = state.shape
    own, other = state[0, network.target], state[0, network.source]
    by_own, by_other = _slopes(lambda *ends: model.link(*ends)[None], own, other)[0]
    # Derivatives of the sum over the links of each node.
    sums = torch.diag(network.collect(network.weight * by_own))
    sums = sums.index_put(
        (network.target, network.source), network.weight * by_other, accumulate=True
    )
    total = network.collect(network.weight * model.link(own, other))
    slope = state.new_zeros(variables, size, variables, size)
    for i, (*by_state, by_total) in enumerate(
        _slopes(lambda *now: _node(model, *now), *state.unbind(), total)
    ):
        for j, values in enumerate(by_state):
            slope[i, :, j] = torch.diag(values)
        slope[i, :, 0] += by_total[:, None] * sums
    return slope.reshape(variables * size, variables * size)


def _slopes(function: Callable[..., Tensor], *values: Tensor) -> list[list[Tensor]]:
    """Find the derivatives of each result by each value, if every element is alone."""
    with torch.enable_grad():
        values = tuple(value.detach().clone().requires_grad_() for value in values)
        found = []
        for result in function(*values):
            slopes: Sequence[Tensor | None] = [None] * len(values)
            if result.requires_grad:
                slopes = torch.autograd.grad(
                    result.sum(), values, retain_graph=True, allow_unused=True
                )
            found.append(
                [
                    torch.zeros_like(value) if slope is None else slope
                    for slope, value in zip(slopes, values, strict=True)
                ]
            )
    return found
