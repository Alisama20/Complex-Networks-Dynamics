"""Who should get the vaccine first? With the real contacts of 403 people in a conference.

The file conference.csv has the time that each pair of people spent face to face in each day. The
people meet during half of the day, and the two days of the conference repeat.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import netdyn as nd

FOLDER = Path(__file__).parent
IMAGE = FOLDER.parent / "docs" / "images" / "vaccine.png"
RUNS = 300
PARTS = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
DAY, ONE, TWO, SECONDS = np.loadtxt(FOLDER / "conference.csv", delimiter=",", dtype=int).T
SIZE = TWO.max() + 1
generator = np.random.default_rng(1)

# Seconds of contact for each day of simulation, while the people are together.
contacts = np.zeros((2, SIZE, SIZE))
contacts[DAY - 1, ONE, TWO] = contacts[DAY - 1, TWO, ONE] = SECONDS / 0.5
days = nd.Calendar([(contacts[0], 0.5), (None, 0.5), (contacts[1], 0.5), (None, 0.5)])
together = contacts.sum(0)
# The person k has the part between k and k + 1, divided as their time with the others.
steps = (together / together.sum(1, keepdims=True)).cumsum(1)
steps[:, -1] = 1
steps = (steps + np.arange(SIZE)[:, None]).ravel()

# A person infects with a probability of 0.0003 for each second. This begins after one day, and
# it ends two days later. All the durations are means.
disease = nd.SEIR(infection=3e-4, onset=1, recovery=0.5)


def anybody():
    """Order the people at random."""
    return generator.permutation(SIZE)


def friends():
    """Ask people at random for somebody that they meet, without knowing the network."""
    asked = generator.integers(SIZE, size=20 * SIZE)
    named = np.searchsorted(steps, asked + generator.random(len(asked))) - SIZE * asked
    people, first = np.unique(named, return_index=True)
    return people[first.argsort()]


def busiest():
    """Begin with the people that spend more time with others."""
    return np.argsort(-together.sum(1))


def outbreaks(choose):
    """Return the mean number of infections for each part of the people and each day."""
    vaccine, first = np.zeros((2, len(PARTS) * RUNS, SIZE), bool)
    for run in range(len(vaccine)):
        vaccine[run, choose()[: round(PARTS[run // RUNS] * SIZE)]] = True
        first[run, generator.choice(np.flatnonzero(~vaccine[run]))] = True
    start = {"recovered": vaccine, "infected": first}
    time = np.arange(0, 51)
    run = nd.simulate(disease, days, time, start=start, runs=len(vaccine), step=0.2, seed=1)
    healthy = run["susceptible"].sum(-1).double()
    return (healthy[0] - healthy).reshape(len(time), len(PARTS), RUNS).mean(-1).T


def main():
    kinds = (
        (anybody, "#9aa5b1", "people at random"),
        (friends, "#2a78d6", "somebody that a random person meets"),
        (busiest, "#d1495b", "who spends more time with others"),
    )
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for choose, color, label in kinds:
        curves = outbreaks(choose)
        total = curves[:, -1]
        print(f"{label}:", total.round().int().tolist())
        left.plot(100 * PARTS, total, "o-", color=color, label=label)
        right.plot(curves[2], color=color)
        if choose is anybody:
            right.plot(curves[0], color="#2b2d42", ls="--", label="without the vaccine")
    left.set(xlabel="people with the vaccine (%)", ylabel="mean number of infections")
    left.legend(frameon=False, title="Who gets it first")
    right.set(xlabel="days", ylabel="mean number of infections")
    right.set_title("With the vaccine for 10 % of the people", fontsize=10)
    right.legend(frameon=False)
    for axis in (left, right):
        axis.set_ylim(bottom=0)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(IMAGE, dpi=150)


if __name__ == "__main__":
    main()
