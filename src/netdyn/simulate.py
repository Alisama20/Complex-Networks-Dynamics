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

from .models import Flow, Model, Stages, Switch
from .network import Calendar, Network


@dataclass(frozen=True)
class Run:
    """Result of a simulation.

    ``run["v"]`` is the variable ``v`` of the model. Its first index is the time and the last one
    the node. If there are several runs, they are in the middle. After a simulation of `Stages`,
    ``run["infected"]`` says which nodes are in that state.
    """

    time: Tensor
    states: dict[str, Tensor]
    names: tuple[str, ...] = ()

    def __getitem__(self, variable: str) -> Tensor:
        """Return a variable, or the nodes in a state."""
        if variable in self.names:
            return self.states["state"] == self.names.index(variable)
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
        One of the package, or yours from `Flow`, `Switch` or `Stages`.
    network
        What `Network` accepts, such as a graph of NetworkX or a matrix. If the links change with
        the time, a `Calendar`.
    time
        Times of the results, from the start. A number means 201 times from zero to it.
    start
        State at the beginning: a dictionary with the variables, or only the values if the model
        has one variable. The values are a number for all the nodes, one for each node, or one for
        each run and node. In a `Switch`, a number between zero and one is the probability of the
        state one. In `Stages`, a dictionary with the probability of some states, and the rest of
        the nodes have the first state that is not in it. By default the model chooses.
    runs
        Number of simulations at the same time, each one with its own random numbers.
    step
        Not for `Flow`. The error falls with its square, and there is no error in the equilibrium
        of `Hopfield`.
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
    calendar = network if isinstance(network, Calendar) else Calendar([(network, math.inf)])
    times = torch.as_tensor(time, dtype=torch.float64).detach().cpu()
    if times.ndim == 0:
        times = torch.linspace(0, float(times), 201, dtype=torch.float64)
    if len(times) == 0 or times[0] < 0 or bool((times.diff() <= 0).any()):
        raise ValueError("the times must be positive and increase")
    if not isinstance(model, Flow | Switch | Stages):
        raise TypeError("the model must be a Flow, a Switch or Stages")
    if step <= 0 or tolerance <= 0:
        raise ValueError("the step and the tolerance must be positive")
    generator = torch.Generator()
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    shape = (calendar.size,) if runs is None else (runs, calendar.size)
    state = _start(model, start, shape, generator)
    if isinstance(model, Flow):
        # The processors of Apple have no numbers of 64 bits.
        kind = torch.float32 if torch.device(device or "cpu").type == "mps" else torch.float64
        state = state.to(device, kind)
        found = _flow(model.to(device, kind), calendar.to(device, kind), state, times, tolerance)
    else:
        found = _switch(model, calendar, state, times, step, generator, device)
    return Run(
        times.to(found.device, found.dtype if found.is_floating_point() else None),
        dict(zip(model.variables, found.unbind(1), strict=True)),
        model.states if isinstance(model, Stages) else (),
    )


def _start(model: Model, start: Any, shape: tuple[int, ...], generator: torch.Generator) -> Tensor:
    """State at the beginning, with the variables in the first index."""
    if isinstance(model, Stages):
        return _stages(model, start, shape, generator)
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
        wide = _wide(value, shape)
        if isinstance(model, Switch):
            if wide.min() < 0 or wide.max() > 1:
                raise ValueError("the start of a Switch must be between zero and one")
            wide = (torch.rand(shape, generator=generator, dtype=torch.float64) < wide).double()
        found.append(wide)
    return torch.stack(found)


def _wide(value: Any, shape: tuple[int, ...]) -> Tensor:
    """Give the shape of the nodes to what the user writes."""
    tensor = torch.as_tensor(value, dtype=torch.float64).cpu()
    try:
        return tensor.expand(shape)
    except RuntimeError:
        message = f"the start has the shape {tuple(tensor.shape)} and the nodes {shape}"
        raise ValueError(message) from None


def _stages(
    model: Stages, start: Any, shape: tuple[int, ...], generator: torch.Generator
) -> Tensor:
    """Numbers of the states at the beginning."""
    count = len(model.states)
    if start is None:
        (start,) = model.initial(shape, generator)
    if isinstance(start, Mapping) and set(start) != {"state"}:
        if unknown := set(start) - set(model.states):
            raise ValueError(f"the model has no state {', '.join(sorted(unknown))}")
        chance = torch.stack([_wide(start.get(name, 0), shape) for name in model.states])
        rest = 1 - chance.sum(0)
        if chance.min() < 0 or rest.min() < -1e-9:
            raise ValueError("the probabilities of the states must be positive and add up to one")
        others = [k for k, name in enumerate(model.states) if name not in start]
        if others:
            chance[others[0]] = rest.clamp(min=0)
        elif rest.max() > 1e-9:
            raise ValueError("the probabilities of the states must be positive and add up to one")
        random = torch.rand(shape, generator=generator, dtype=torch.float64)
        return (chance.cumsum(0)[:-1] <= random).sum(0)[None]
    state = _wide(start["state"] if isinstance(start, Mapping) else start, shape)
    if bool((state != state.round()).any()) or state.min() < 0 or state.max() >= count:
        raise ValueError(
            "the start of Stages needs a dictionary with the probability of some states, or the "
            f"number of the state of each node, from 0 to {count - 1}"
        )
    return state[None].long()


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


def _flow(
    model: Flow, calendar: Calendar, state: Tensor, times: Tensor, tolerance: float
) -> Tensor:
    """Solve the equations with a Runge-Kutta method of order five that chooses its steps."""
    found = []
    for number, duration, inside in calendar.pieces(times.tolist()):
        network = calendar.networks[number]
        # The solver needs different times, from the start to the end of the piece.
        moments = sorted({0.0, duration, *inside})
        if len(moments) == 1:
            found += [state] * len(inside)
            continue
        path = odeint(
            lambda _, now, network=network: _rate(model, network, now),
            state,
            torch.tensor(moments, dtype=state.dtype, device=state.device),
            rtol=tolerance,
            atol=tolerance / 100,
            method="dopri5",
        )
        found += [path[moments.index(moment)] for moment in inside]
        state = path[-1]
    return torch.stack(found)


@dataclass(frozen=True, eq=False)
class _Block:
    """Nodes without links between them, with their model and the links that arrive."""

    model: Any
    nodes: Tensor
    matrix: Tensor
    strength: Tensor


def _blocks(model: Switch | Stages, network: Network, device: Any = None) -> list[_Block]:
    """Divide the nodes in blocks without links inside."""
    if bool((network.source == network.target).any()):
        raise ValueError("in a Switch and in Stages a node cannot have a link to itself")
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


class _Totals(Mapping[str, Tensor]):
    """Sum of the links to some nodes from the ones in each state, only if somebody asks."""

    def __init__(self, names: tuple[str, ...], block: _Block, state: _State) -> None:
        self.names, self.block, self.state = names, block, state

    def __getitem__(self, name: str) -> Tensor:
        return (self.block.matrix @ self.state.nodes_in(self.names.index(name))).T

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)


class _State:
    """Number of the state of each node, and tables of zeros and ones for the sums."""

    def __init__(self, numbers: Tensor) -> None:
        self.numbers = numbers
        self.tables: dict[int, Tensor] = {}

    def nodes_in(self, number: int) -> Tensor:
        """Return a table with a one for the nodes in a state."""
        if number not in self.tables:
            self.tables[number] = (self.numbers == number).float()
        return self.tables[number]

    def change(self, nodes: Tensor, numbers: Tensor) -> None:
        """Write the new states of some nodes."""
        self.numbers[nodes] = numbers
        for number, table in self.tables.items():
            table[nodes] = (numbers == number).float()


def _flip(block: _Block, state: _State, duration: float, generator: torch.Generator) -> None:
    """Change the nodes of a block of a `Switch`."""
    chance = _chance(block, state.nodes_in(1), duration)
    random = torch.rand(chance.shape, generator=generator, device=chance.device)
    state.change(block.nodes, (random < chance).T.byte())


def _jump(block: _Block, state: _State, duration: float, generator: torch.Generator) -> None:
    """Change the nodes of a block of `Stages`.

    The rates are constant, because the neighbours wait. So the time until the next change of a
    node is an exponential number, and it changes again until the duration ends.
    """
    names = block.model.states
    now = state.numbers[block.nodes]
    shape = now.T.shape
    changes = block.model.rates(_Totals(names, block, state), block.strength)
    if unknown := {name for pair in changes for name in pair} - set(names):
        raise ValueError(f"the model has no state {', '.join(sorted(unknown))}")
    rates = torch.stack(
        [
            torch.as_tensor(rate, dtype=torch.float32, device=now.device).expand(shape).reshape(-1)
            for rate in changes.values()
        ]
    )
    before, after = torch.tensor(
        [[names.index(name) for name in pair] for pair in changes], device=now.device
    ).T
    now = now.T.reshape(-1).long()
    place, left = torch.arange(len(now), device=now.device), torch.tensor(duration)
    while len(place):
        # At the beginning these are all the nodes, and there is no need to copy them.
        some = slice(None) if len(place) == len(now) else place
        possible = torch.where(before[:, None] == now[some], rates[:, some], 0)
        speed = possible.sum(0)
        random = torch.rand(speed.shape, generator=generator, device=now.device)
        ready = random < -torch.expm1(-speed * left)
        place, possible = place[ready], possible[:, ready].cumsum(0)
        left = left.to(speed).expand_as(speed)[ready] + torch.log1p(-random[ready]) / speed[ready]
        random = torch.rand(left.shape, generator=generator, device=now.device) * possible[-1:]
        choice = (possible <= random).sum(0).clamp(max=len(after) - 1)
        now[place] = after[choice]
    state.change(block.nodes, now.reshape(shape).T.byte())


def _switch(
    model: Switch | Stages,
    calendar: Calendar,
    start: Tensor,
    times: Tensor,
    step: float,
    seeds: torch.Generator,
    device: torch.device | str | None,
) -> Tensor:
    """Change the nodes at random, one block after another."""
    blocks: dict[int, list[_Block]] = {}
    generator = torch.Generator(device or "cpu")
    generator.manual_seed(int(torch.randint(2**62, (), generator=seeds)))
    state = _State(start[0].byte().reshape(-1, calendar.size).T.contiguous().to(device))
    change = _flip if isinstance(model, Switch) else _jump
    found = list[Tensor]()
    for number, duration, inside in calendar.pieces(times.tolist()):
        if number not in blocks:
            blocks[number] = _blocks(model, calendar.networks[number], device)
        now = 0.0
        for time in inside if inside and inside[-1] == duration else [*inside, duration]:
            steps = math.ceil((time - now) / step - 1e-9)
            for block, length in _schedule(blocks[number], steps, (time - now) / max(steps, 1)):
                change(block, state, length, generator)
            if time in inside:
                found.append(state.numbers.T.reshape(start[0].shape).clone())
            now = time
    result = torch.stack(found)[:, None]
    return result.bool() if isinstance(model, Switch) else result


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
