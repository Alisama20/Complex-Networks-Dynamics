"""Simulate the dynamics of networks with PyTorch, and find their links."""

from .infer import Links, find_links
from .measure import disagreement, memory, order_parameter, overlap
from .models import (
    Epidemic,
    FitzHughNagumo,
    Flow,
    HodgkinHuxley,
    Hopfield,
    Kuramoto,
    Languages,
    LotkaVolterra,
    PowerGrid,
    Switch,
    Voter,
)
from .network import Network
from .simulate import Equilibrium, Run, equilibrium, simulate

__all__ = [
    "Epidemic",
    "Equilibrium",
    "FitzHughNagumo",
    "Flow",
    "HodgkinHuxley",
    "Hopfield",
    "Kuramoto",
    "Languages",
    "Links",
    "LotkaVolterra",
    "Network",
    "PowerGrid",
    "Run",
    "Switch",
    "Voter",
    "disagreement",
    "equilibrium",
    "find_links",
    "memory",
    "order_parameter",
    "overlap",
    "simulate",
]

__version__ = "0.2.0"
