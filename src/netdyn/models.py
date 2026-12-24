"""Models of the nodes and of the links."""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self, TypeAlias

import numpy as np
import torch
from torch import Tensor

Values: TypeAlias = Any
"""One number for all the nodes, or an array, a list or a tensor with one for each."""


class Model(ABC):
    """What `Flow`, `Switch` and `Stages` have in common."""

    variables: ClassVar[tuple[str, ...]]

    @abstractmethod
    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """State at the beginning if the user gives none, with a value for each variable."""

    def to(self, device: torch.device | str | None, dtype: torch.dtype) -> Self:
        """Copy the parameters to a device. It only does something with a dataclass."""
        return self._change(
            lambda value: (
                value if isinstance(value, Tensor) else torch.from_numpy(np.array(value, float))
            ).to(device, dtype)
        )

    def at(self, nodes: Tensor, size: int) -> Self:
        """Copy the model with the parameters of only some nodes."""
        return self._change(
            lambda value: value[..., nodes] if value.shape[-1:] == (size,) else value
        )

    def _change(self, function: Callable[[Any], Tensor]) -> Self:
        """Apply a function to the parameters that are not a number."""
        if not dataclasses.is_dataclass(self):
            return self
        changed = {
            field.name: function(value)
            for field in dataclasses.fields(self)
            if isinstance(value := getattr(self, field.name), Tensor | np.ndarray | list | tuple)
        }
        return dataclasses.replace(self, **changed)


class Flow(Model):
    r"""Quantities that change continuously.

    Each node has one or more variables, and the first one, :math:`x_i`, travels through the
    links. With :math:`A_{ij}` the strength of the link from j to i,

    .. math:: \dot x_i = \mathrm{node}\Big(x_i, \dots, \sum_j A_{ij}\,\mathrm{link}(x_i, x_j)\Big).

    To make a model, write a class with these two functions. They receive tensors, so they need
    the functions of PyTorch. If the class is a dataclass, its parameters can be a number, or an
    array with one for each node.

    Examples
    --------
    Heat that goes from hot nodes to cold ones:

    >>> import networkx as nx
    >>> from netdyn import simulate
    >>> class Heat(Flow):
    ...     variables = ("temperature",)
    ...
    ...     def node(self, temperature, total):
    ...         return total
    ...
    ...     def link(self, own, other):
    ...         return other - own
    >>> run = simulate(Heat(), nx.path_graph(3), time=20, start=[0, 0, 30])
    >>> [round(value, 2) for value in run["temperature"][-1].tolist()]
    [10.0, 10.0, 10.0]
    """

    variables: ClassVar[tuple[str, ...]] = ("x",)

    @abstractmethod
    def node(self, *args: Any, **kwargs: Any) -> Any:
        """Return the rates of the variables, from the variables and the sum over the links."""

    @abstractmethod
    def link(self, own: Tensor, other: Tensor) -> Tensor:
        """Return the effect of the other node of a link, from the first variable of both."""

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """Random numbers between zero and one."""
        return tuple(torch.rand(shape, generator=generator) for _ in self.variables)


@dataclass(frozen=True)
class Kuramoto(Flow):
    r"""Oscillators that pull each other: :math:`\dot\theta_i = \omega_i + K\sum_j A_{ij}\sin(\theta_j - \theta_i)`.

    Fireflies, pacemaker cells and clocks. Above some coupling they synchronize.

    References
    ----------
    Y. Kuramoto, *International Symposium on Mathematical Problems in Theoretical Physics*, 420
    (1975).
    """  # noqa: E501

    frequency: Values = 0.0
    coupling: Values = 1.0
    variables: ClassVar[tuple[str, ...]] = ("phase",)

    def node(self, phase: Tensor, total: Tensor) -> Any:
        """Return the velocity of the phase."""
        return self.frequency + self.coupling * total

    def link(self, own: Tensor, other: Tensor) -> Tensor:
        """Pull to the phase of the other."""
        return torch.sin(other - own)

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """Random phases."""
        return (2 * torch.pi * torch.rand(shape, generator=generator),)


@dataclass(frozen=True)
class PowerGrid(Flow):
    r"""Generators and consumers of electricity: :math:`\ddot\theta_i = P_i - \alpha\dot\theta_i + K\sum_j A_{ij}\sin(\theta_j - \theta_i)`.

    Each node is a machine that turns, with a positive power if it is a generator. If a line
    cannot carry the power, the machines lose the common frequency, and there is a blackout.

    References
    ----------
    G. Filatrella, A. H. Nielsen and N. F. Pedersen, *European Physical Journal B* **61**, 485
    (2008).
    """  # noqa: E501

    power: Values
    damping: Values = 0.1
    coupling: Values = 1.0
    variables: ClassVar[tuple[str, ...]] = ("phase", "frequency")

    def node(self, phase: Tensor, frequency: Tensor, total: Tensor) -> tuple[Any, ...]:
        """Return the velocity and the acceleration of the phase."""
        return frequency, self.power - self.damping * frequency + self.coupling * total

    def link(self, own: Tensor, other: Tensor) -> Tensor:
        """Power that arrives through a line of unit capacity."""
        return torch.sin(other - own)

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """All the machines together."""
        return 0.0, 0.0


@dataclass(frozen=True)
class FitzHughNagumo(Flow):
    r"""Simple neurons with electrical synapses.

    .. math::
        \dot v_i = v_i - v_i^3/3 - w_i + I_i + g\sum_j A_{ij}(v_j - v_i), \qquad
        \dot w_i = \varepsilon\,(v_i + a - b\,w_i).

    References
    ----------
    R. FitzHugh, *Biophysical Journal* **1**, 445 (1961).
    """

    current: Values = 0.0
    coupling: Values = 0.0
    a: Values = 0.7
    b: Values = 0.8
    slowness: Values = 0.08
    variables: ClassVar[tuple[str, ...]] = ("v", "w")

    def node(self, v: Tensor, w: Tensor, total: Tensor) -> tuple[Any, ...]:
        """Return the rates of the voltage and of the recovery."""
        voltage = v - v**3 / 3 - w + self.current + self.coupling * total
        return voltage, self.slowness * (v + self.a - self.b * w)

    def link(self, own: Tensor, other: Tensor) -> Tensor:
        """Difference of voltage."""
        return other - own

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """Neurons at rest without current, for the usual parameters."""
        return -1.1994, -0.6243


@dataclass(frozen=True)
class HodgkinHuxley(Flow):
    """Neurons of the giant axon of the squid with electrical synapses.

    The voltage is in millivolts, the time in milliseconds, the current in microamperes for each
    square centimetre and the conductances in millisiemens for each square centimetre. The
    temperature is the one of the experiments, 6.3 degrees Celsius.

    References
    ----------
    A. L. Hodgkin and A. F. Huxley, *Journal of Physiology* **117**, 500 (1952).
    """

    current: Values = 0.0
    coupling: Values = 0.0
    sodium: Values = 120.0
    potassium: Values = 36.0
    leak: Values = 0.3
    variables: ClassVar[tuple[str, ...]] = ("v", "m", "h", "n")

    def node(self, v: Tensor, m: Tensor, h: Tensor, n: Tensor, total: Tensor) -> tuple[Any, ...]:
        """Return the rates of the voltage and of the three gates."""
        current = (
            self.sodium * m**3 * h * (v - 50)
            + self.potassium * n**4 * (v + 77)
            + self.leak * (v + 54.387)
        )
        return (
            self.current - current + self.coupling * total,
            _ratio((v + 40) / 10) * (1 - m) - 4 * torch.exp(-(v + 65) / 18) * m,
            0.07 * torch.exp(-(v + 65) / 20) * (1 - h) - torch.sigmoid((v + 35) / 10) * h,
            0.1 * _ratio((v + 55) / 10) * (1 - n) - 0.125 * torch.exp(-(v + 65) / 80) * n,
        )

    def link(self, own: Tensor, other: Tensor) -> Tensor:
        """Difference of voltage."""
        return other - own

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """Neurons at rest without current."""
        return -65.0, 0.0529, 0.5961, 0.3177


def _ratio(x: Tensor) -> Tensor:
    """X / (1 - exp(-x)), also at zero and with its derivative."""
    small = x.abs() < 1e-4
    safe = torch.where(small, 1.0, x)
    return torch.where(small, 1 + x / 2, safe / -torch.expm1(-safe))


@dataclass(frozen=True)
class LotkaVolterra(Flow):
    r"""Species that eat, help or disturb each other: :math:`\dot x_i = x_i\,(r_i - x_i + \sum_j A_{ij}x_j)`.

    The strength of a link is positive if the species j is good for the species i. The unit of
    each population is the one that the environment can feed when its growth is one.

    References
    ----------
    R. M. May, *Nature* **238**, 413 (1972).
    """  # noqa: E501

    growth: Values = 1.0
    variables: ClassVar[tuple[str, ...]] = ("population",)

    def node(self, population: Tensor, total: Tensor) -> Any:
        """Return the rate of the population."""
        return population * (self.growth - population + total)

    def link(self, own: Tensor, other: Tensor) -> Tensor:
        """Return the population of the other species."""
        return other


class Switch(Model):
    r"""Nodes with two states, zero and one, that change at random.

    A node goes from zero to one with a probability for each unit of time, and back with another.
    Both depend on :math:`\sum_j A_{ij}s_j`, the sum of the strengths of the links from nodes in
    the state one.

    To make a model, write a class with the function `rates`. If it is a dataclass, its parameters
    can be a number, or an array with one for each node.

    Examples
    --------
    People who start to use something if at least two friends use it:

    >>> import networkx as nx
    >>> from netdyn import simulate
    >>> class Fashion(Switch):
    ...     def rates(self, total, strength):
    ...         return total >= 2, 0
    >>> start = [1, 1, 0, 0, 0, 0]
    >>> run = simulate(Fashion(), nx.circulant_graph(6, [1, 2]), time=50, start=start, seed=1)
    >>> run["state"][-1].tolist()
    [True, True, True, True, True, True]
    """

    variables: ClassVar[tuple[str, ...]] = ("state",)

    @abstractmethod
    def rates(self, total: Tensor, strength: Tensor) -> tuple[Any, Any]:
        """Return the rates from zero to one and from one to zero.

        Parameters
        ----------
        total
            Sum of the strengths of the links from nodes in the state one.
        strength
            Sum of the strengths of all the links that arrive.
        """

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """Each node has the state one with a probability of one half."""
        return (0.5,)


def _share(total: Tensor, strength: Tensor) -> tuple[Tensor, Tensor]:
    """Fractions of the neighbours in the states one and zero. Both are zero without neighbours."""
    alone = strength == 0
    share = total / torch.where(alone, 1, strength)
    return share, torch.where(alone, 0, 1 - share).clamp(min=0)


@dataclass(frozen=True)
class Voter(Switch):
    """Opinions: each person copies a random neighbour once for each unit of time.

    References
    ----------
    R. A. Holley and T. M. Liggett, *Annals of Probability* **3**, 643 (1975).
    """

    def rates(self, total: Tensor, strength: Tensor) -> tuple[Any, Any]:
        """Return the fractions of the neighbours with the other opinion."""
        return _share(total, strength)


@dataclass(frozen=True)
class Languages(Switch):
    r"""Competition of two languages.

    A person changes to the language one with the rate :math:`s\,x^a`, and to the other with
    :math:`(1 - s)(1 - x)^a`. Here x is the fraction of neighbours that speak the language one, s
    its prestige and a the volatility. The value of a in 42 real cases is 1.31(25), and then one
    of the languages dies.

    References
    ----------
    D. M. Abrams and S. H. Strogatz, *Nature* **424**, 900 (2003).
    """

    prestige: Values = 0.5
    volatility: Values = 1.31

    def rates(self, total: Tensor, strength: Tensor) -> tuple[Any, Any]:
        """Return the rates to learn each language."""
        one, zero = _share(total, strength)
        return self.prestige * one**self.volatility, (1 - self.prestige) * zero**self.volatility


@dataclass(frozen=True)
class Epidemic(Switch):
    """Infections that pass through the links, without immunity (the SIS model).

    The unit of time is the mean duration of the infection when the recovery is one.

    References
    ----------
    R. Pastor-Satorras and A. Vespignani, *Physical Review Letters* **86**, 3200 (2001).
    """

    infection: Values
    recovery: Values = 1.0

    def rates(self, total: Tensor, strength: Tensor) -> tuple[Any, Any]:
        """Return the rates of infection and of recovery."""
        return self.infection * total, self.recovery


@dataclass(frozen=True)
class Hopfield(Switch):
    """Neurons that remember patterns.

    The state one means that the neuron fires. `memory` makes the network from the patterns. With
    other networks this is the Ising model of magnetism.

    References
    ----------
    J. J. Hopfield, *Proceedings of the National Academy of Sciences* **79**, 2554 (1982).
    """

    temperature: Values = 0.0

    def rates(self, total: Tensor, strength: Tensor) -> tuple[Any, Any]:
        """Return the rates of the heat bath."""
        field = 2 * total - strength
        temperature = torch.as_tensor(self.temperature, dtype=field.dtype, device=field.device)
        cold = temperature == 0
        fire = torch.sigmoid(2 * field / torch.where(cold, 1, temperature))
        fire = torch.where(cold, (field.sign() + 1) / 2, fire)
        return fire, 1 - fire


class Stages(Model):
    r"""Nodes that change at random between several states.

    To make a model, write a class with the names of the states and the function `rates`. If it is
    a dataclass, its parameters can be a number, or an array with one for each node.

    Examples
    --------
    A forest where the fire goes from tree to tree:

    >>> import networkx as nx
    >>> from netdyn import simulate
    >>> class Forest(Stages):
    ...     states = ("tree", "fire", "ash")
    ...
    ...     def rates(self, total, strength):
    ...         return {("tree", "fire"): 5 * total["fire"], ("fire", "ash"): 1}
    >>> start = {"fire": [1] + 399 * [0]}
    >>> run = simulate(Forest(), nx.grid_graph((20, 20)), time=50, start=start, seed=1)
    >>> int(run["ash"][-1].sum())
    397
    """

    variables: ClassVar[tuple[str, ...]] = ("state",)
    states: ClassVar[tuple[str, ...]]

    @abstractmethod
    def rates(self, total: Mapping[str, Tensor], strength: Tensor) -> dict[tuple[str, str], Any]:
        """Return the rate of each possible change, from one state to another.

        Parameters
        ----------
        total
            For each state, the sum of the strengths of the links from nodes in that state.
        strength
            Sum of the strengths of all the links that arrive.
        """

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """All the states with the same probability."""
        return ({name: 1 / len(self.states) for name in self.states},)


@dataclass(frozen=True)
class SIR(Stages):
    """Infections with immunity: susceptible, infected and recovered.

    With a loss of the immunity, people can have the infection again after some time. For a
    vaccine, some people begin as recovered.

    References
    ----------
    W. O. Kermack and A. G. McKendrick, *Proceedings of the Royal Society A* **115**, 700 (1927).
    """

    states: ClassVar[tuple[str, ...]] = ("susceptible", "infected", "recovered")

    infection: Values
    recovery: Values = 1.0
    loss: Values = 0.0

    def rates(self, total: Mapping[str, Tensor], strength: Tensor) -> dict[tuple[str, str], Any]:
        """Return the rates of infection, of recovery and of loss of the immunity."""
        return {
            ("susceptible", "infected"): self.infection * total["infected"],
            ("infected", "recovered"): self.recovery,
            ("recovered", "susceptible"): self.loss,
        }

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """One infected person out of a hundred."""
        return ({"infected": 0.01},)


@dataclass(frozen=True)
class SEIR(Stages):
    """Infections with immunity, where people do not infect at the beginning.

    An exposed person has the infection, and begins to infect with the rate `onset`.

    References
    ----------
    R. M. Anderson and R. M. May, *Infectious Diseases of Humans*, Oxford (1991).
    """

    states: ClassVar[tuple[str, ...]] = ("susceptible", "exposed", "infected", "recovered")

    infection: Values
    onset: Values = 1.0
    recovery: Values = 1.0

    def rates(self, total: Mapping[str, Tensor], strength: Tensor) -> dict[tuple[str, str], Any]:
        """Return the rates of infection, of the end of the wait and of recovery."""
        return {
            ("susceptible", "exposed"): self.infection * total["infected"],
            ("exposed", "infected"): self.onset,
            ("infected", "recovered"): self.recovery,
        }

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """One infected person out of a hundred."""
        return ({"infected": 0.01},)


@dataclass(frozen=True)
class Rumor(Stages):
    """News that people tell until it is not new any more.

    A spreader tells the rumor to the ones who do not know it, and stops after meeting somebody
    who already knew it.

    References
    ----------
    D. J. Daley and D. G. Kendall, *Nature* **204**, 1118 (1964).
    """

    states: ClassVar[tuple[str, ...]] = ("ignorant", "spreader", "stifler")

    telling: Values = 1.0
    stopping: Values = 1.0

    def rates(self, total: Mapping[str, Tensor], strength: Tensor) -> dict[tuple[str, str], Any]:
        """Return the rates to hear the rumor and to stop."""
        return {
            ("ignorant", "spreader"): self.telling * total["spreader"],
            ("spreader", "stifler"): self.stopping * (total["spreader"] + total["stifler"]),
        }

    def initial(self, shape: tuple[int, ...], generator: torch.Generator) -> tuple[Any, ...]:
        """One spreader out of a hundred people."""
        return ({"spreader": 0.01},)
