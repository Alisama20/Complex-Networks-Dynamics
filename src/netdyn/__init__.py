"""Simulate the dynamics of networks with PyTorch, and find their links."""

from .infer import Links, find_links
from .measure import disagreement, memory, order_parameter, overlap
from .models import (
    SEIR,
    SIR,
    Epidemic,
    FitzHughNagumo,
    Flow,
    HodgkinHuxley,
    Hopfield,
    Kuramoto,
    Languages,
    LotkaVolterra,
    PowerGrid,
    Rumor,
    Stages,
    Switch,
    Voter,
)
from .network import Calendar, Network
from .simulate import Equilibrium, Run, equilibrium, simulate

__all__ = [
    "SEIR",
    "SIR",
    "Calendar",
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
    "Rumor",
    "Run",
    "Stages",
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

__version__ = "0.3.0"
