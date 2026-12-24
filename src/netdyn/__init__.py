"""Simulate the dynamics of networks with PyTorch."""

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
    "LotkaVolterra",
    "Network",
    "PowerGrid",
    "Run",
    "Switch",
    "Voter",
    "disagreement",
    "equilibrium",
    "memory",
    "order_parameter",
    "overlap",
    "simulate",
]

__version__ = "0.1.0"
