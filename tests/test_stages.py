"""Tests of the models with several states, and of the calendars."""

import itertools
import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pytest
import torch
from scipy.linalg import expm

import netdyn as nd

SQUARE = np.array([[0, 1, 0.5], [2, 0, 0], [0, 1, 0]])  # links with directions and strengths


def exact(model, network, start, time):
    """Probability of each state of the whole network, from the equation of all of them."""
    size, names = len(network), model.states
    every = list(itertools.product(range(len(names)), repeat=size))
    place = {state: k for k, state in enumerate(every)}
    rates = np.zeros((len(every), len(every)))
    for state in every:
        now = np.array(state)
        total = {n: torch.tensor(network @ (now == k)) for k, n in enumerate(names)}
        for (one, two), rate in model.rates(total, torch.tensor(network.sum(1))).items():
            speed = torch.as_tensor(rate, dtype=torch.float64).expand(size)
            for node in np.flatnonzero(now == names.index(one)):
                other = (*state[:node], names.index(two), *state[node + 1 :])
                rates[place[other], place[state]] += float(speed[node])
    rates -= np.diag(rates.sum(0))
    return every, expm(rates * time)[:, place[tuple(start)]]


@pytest.mark.parametrize(
    ("model", "start"),
    [
        (nd.SIR(0.8, recovery=[1, 0.5, 2], loss=0.7), (1, 0, 2)),
        (nd.SEIR(1.5, onset=2, recovery=0.5), (2, 0, 0)),
        (nd.Rumor(2, stopping=0.5), (0, 1, 0)),
    ],
)
def test_the_probabilities_are_those_of_the_exact_equation(model, start):
    runs = 200_000
    every, chance = exact(model, SQUARE, start, 1.5)
    run = nd.simulate(model, SQUARE, [1.5], start=start, runs=runs, step=0.05, seed=2)
    powers = len(model.states) ** torch.arange(2, -1, -1)
    count = torch.bincount((run["state"][0].long() * powers).sum(-1), minlength=len(every))
    error = np.sqrt(chance * (1 - chance) / runs) + 1e-9
    assert np.abs(count.numpy() / runs - chance).max() < 0.003
    assert (np.abs(count.numpy() / runs - chance) / error)[chance > 1e-3].max() < 4.5


def test_the_size_of_an_epidemic_with_four_random_contacts():
    # J. C. Miller, A. C. Slim and E. M. Volz, Journal of the Royal Society Interface 9, 890 (2012)
    infection, first, size = 0.8, 0.1, 20_000
    people = nx.random_regular_graph(4, size, seed=1)
    run = nd.simulate(
        nd.SIR(infection), people, [3, 40], start={"infected": first}, runs=20, seed=1
    )
    safe, moments = 1.0, []
    for k in range(40_000):
        rate = 1 - safe + infection * ((1 - first) * safe**3 - safe)
        safe += rate * 1e-3
        if k + 1 in (3000, 40_000):
            moments.append((1 - first) * safe**4)
    found = run["susceptible"].double().mean((1, 2)).numpy()
    assert np.abs(found - moments).max() < 0.01
    assert not run["infected"][1].any()


def test_two_states_are_a_switch():
    class Infection(nd.Stages):
        states = ("healthy", "ill")

        def rates(self, total, strength):
            return {("healthy", "ill"): 0.7 * total["ill"], ("ill", "healthy"): 1}

    graph = nx.path_graph(4)
    times, runs = [0.5, 2], 100_000
    one = nd.simulate(Infection(), graph, times, start={"ill": 0.5}, runs=runs, seed=1)
    two = nd.simulate(nd.Epidemic(0.7), graph, times, start=0.5, runs=runs, seed=2)
    assert (one["ill"].double().mean(1) - two["state"].double().mean(1)).abs().max() < 0.01


def test_a_rumor_does_not_reach_everybody():
    # The chain of the changes gives the exact mean if everybody knows everybody.
    size = 12
    chance = np.zeros((size + 1, size + 1))
    chance[size - 1, 1] = 1  # ignorant people and spreaders
    for ignorant in range(size - 1, -1, -1):
        for spreader in range(size, 0, -1):
            now = chance[ignorant, spreader]
            if now == 0:
                continue
            tell = ignorant / (size - 1)
            if ignorant:
                chance[ignorant - 1, spreader + 1] += now * tell
            chance[ignorant, spreader - 1] += now * (1 - tell)
    mean = (chance[:, 0] * np.arange(size + 1)).sum()
    start = {"spreader": [1] + (size - 1) * [0]}
    run = nd.simulate(
        nd.Rumor(), nx.complete_graph(size), [0, 20], start=start, runs=5000, step=0.05, seed=1
    )
    assert not run["spreader"][-1].any()
    assert abs(float(run["ignorant"][-1].sum(-1).double().mean()) - mean) < 0.1


def test_a_vaccine_is_a_person_that_begins_recovered():
    people = nx.star_graph(50)
    center = np.arange(51) == 0
    start = {"recovered": center, "infected": ~center * 0.1}
    run = nd.simulate(nd.SIR(100), people, [0, 5], start=start, runs=50, seed=1)
    assert torch.equal(run["susceptible"][0], run["susceptible"][1])


def test_the_start():
    model, graph = nd.SIR(1), nx.path_graph(1000)
    first = nd.simulate(model, graph, [0], seed=1)
    assert 0 < first["infected"].sum() < 30
    assert not first["recovered"].any()
    parts = {"susceptible": 0.5, "infected": 0.2, "recovered": 0.3}
    every = nd.simulate(model, graph, [0], start=parts, runs=100, seed=1)
    for name, part in parts.items():
        assert abs(float(every[name].double().mean()) - part) < 0.01
    half = nd.simulate(model, graph, [0], start={"susceptible": 0.4}, seed=1)
    assert set(half["state"].unique().tolist()) == {0, 1}
    run = nd.simulate(model, graph, 5, start=[1] + 999 * [0], seed=1)
    again = nd.simulate(model, graph, [0], start=run.last)
    assert torch.equal(again["state"][0], run["state"][-1])

    class Colors(nd.Stages):
        states = ("red", "green", "blue")

        def rates(self, total, strength):
            return {("red", "green"): 0}

    same = nd.simulate(Colors(), graph, [1], runs=20, seed=1)["state"]
    assert (same.flatten().long().bincount() / 20_000 - 1 / 3).abs().max() < 0.02


@pytest.mark.parametrize(
    ("start", "message"),
    [
        ({"ill": 1}, "no state ill"),
        ({"infected": 0.7, "recovered": 0.7}, "add up to one"),
        ({"infected": -0.1}, "add up to one"),
        ({"infected": 0.5, "recovered": 0.1, "susceptible": 0.1}, "add up to one"),
        (0.01, "dictionary"),
        ([0, 1, 3], "from 0 to 2"),
        ({"infected": [1, 0]}, "shape"),
    ],
)
def test_wrong_starts(start, message):
    with pytest.raises(ValueError, match=message):
        nd.simulate(nd.SIR(1), nx.path_graph(3), 1, start=start)


def test_wrong_changes():
    class Wrong(nd.Stages):
        states = ("a", "b")

        def rates(self, total, strength):
            return {("a", "c"): 1}

    with pytest.raises(ValueError, match="no state c"):
        nd.simulate(Wrong(), nx.path_graph(3), 1)


def test_the_sums_are_a_dictionary():
    seen = {}

    @dataclass(frozen=True)
    class Look(nd.Stages):
        states = ("a", "b")

        def rates(self, total, strength):
            seen.update(total)
            assert len(total) == 2
            return {("a", "b"): 0}

    nd.simulate(Look(), nx.star_graph(3), [0.1], start=[0, 1, 1, 0])
    assert set(seen) == {"a", "b"}


# Calendars


def test_an_infection_only_during_the_day():
    infection, day = 3.0, 0.25
    meeting = nd.Calendar([(nx.path_graph(2), day), (None, 1 - day)])
    run = nd.simulate(
        nd.SIR(infection), meeting, [0.1, 0.6, 1.1], start=[1, 0], runs=200_000, step=0.02, seed=1
    )

    # While they are together, the first of the two events ends the danger.
    speed, meet = infection + 1, infection / (infection + 1)
    one = meet * (1 - math.exp(-speed * 0.1))
    first = meet * (1 - math.exp(-speed * day))
    still = math.exp(-speed * day - (1 - day))  # nothing happened in the first day
    second = first + still * meet * (1 - math.exp(-speed * 0.1))
    caught = 1 - run["susceptible"][:, :, 1].double().mean(1)
    assert np.abs(caught.numpy() - [one, first, second]).max() < 0.005


def test_heat_only_goes_through_the_links_of_the_moment():
    class Heat(nd.Flow):
        variables = ("heat",)

        def node(self, heat, total):
            return total

        def link(self, own, other):
            return other - own

    calendar = nd.Calendar([(nx.path_graph(2), 0.5), (None, 1), (3 * np.eye(2)[::-1], 0.25)])
    times = [0, 0.2, 0.5, 1, 1.5, 1.6, 1.75, 2]
    together = np.array([0, 0.2, 0.5, 0.5, 0.5, 0.8, 1.25, 1.5])  # time multiplied by strength
    run = nd.simulate(Heat(), calendar, times, start=[1, 0], tolerance=1e-9)
    difference = run["heat"][:, 0] - run["heat"][:, 1]
    assert np.abs(difference.numpy() - np.exp(-2 * together)).max() < 1e-7


def test_a_calendar_with_one_network_is_that_network():
    graph = nx.gnp_random_graph(30, 0.2, seed=1)
    for model in (nd.SIR(0.5), nd.Epidemic(0.5), nd.Kuramoto(1, 0.1)):
        name = model.variables[0]
        one = nd.simulate(model, graph, 4, seed=1)[name]
        two = nd.simulate(model, nd.Calendar([(graph, math.inf)]), 4, seed=1)[name]
        assert torch.equal(one, two)


@pytest.mark.parametrize(
    ("parts", "message"),
    [
        ([(None, 1)], "at least one network"),
        ([(nx.path_graph(2), 1), (nx.path_graph(3), 1)], "same nodes"),
        ([(nx.path_graph(2), 1), (None, 0)], "positive"),
    ],
)
def test_wrong_calendars(parts, message):
    with pytest.raises(ValueError, match=message):
        nd.Calendar(parts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="it needs a graphics card")
def test_the_graphics_card():
    graph = nx.random_regular_graph(4, 5000, seed=1)
    calendar = nd.Calendar([(graph, 0.5), (None, 0.5)])
    one, two = (
        nd.simulate(nd.SEIR(2), calendar, [10], runs=20, seed=1, device=device)["recovered"]
        for device in ("cpu", "cuda")
    )
    assert abs(float(one.double().mean()) - float(two.double().mean())) < 0.02
