# netdyn

[![CI](https://github.com/Alisama20/netdyn/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/netdyn/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/netdyn)](https://pypi.org/project/netdyn/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/netdyn/blob/main/examples/netdyn.ipynb)

**What happens in a network: epidemics, neurons, opinions, ecosystems and power grids, with PyTorch.**

Give it a graph of [NetworkX](https://networkx.org/) or a matrix, and choose what each node does. `netdyn` simulates it on the processor or on a graphics card, finds the states of equilibrium, and says whether they are stable.

<img width="860" alt="An infection in a network of people, clocks that synchronize with their neighbours, a signal that travels between neurons, and a memory that repairs a damaged picture of a heart" src="docs/images/overview.png">

- **Twelve models** ready to use, each one with its paper.
- **Real contacts**: links with a strength, that change between the day and the night.
- **Your own model** in a few lines: what a node does, and what goes through a link.
- **The links of a network**, from the signals of its nodes. It found the wires of a real experiment, and also some that are probably in the wrong place.
- **Equilibrium and stability** of any model, without a derivative by hand.
- **Many simulations at once**, on the processor or on a graphics card.
- **Gradients** of the result, to fit or to optimize a network.
- **Compared with papers**: each result in the [table](#accuracy) has a reference.

## Installation

```bash
pip install netdyn
```

For a graphics card, first install PyTorch [with support for it](https://pytorch.org/get-started/locally/).

## Quick start

An infection in a network of 10000 people, 20 times:

```python
import networkx as nx
import numpy as np
from netdyn import Epidemic, simulate

people = nx.barabasi_albert_graph(10_000, 3, seed=1)
run = simulate(Epidemic(infection=0.2), people, time=50, start=0.01, runs=20, seed=1)

run["state"].shape  # 201 times, 20 runs and 10000 people
run["state"][-1].double().mean()  # 0.266, the fraction of infected people at the end
```

With `device="cuda"` it goes to the graphics card. The results are tensors of PyTorch, and Matplotlib can draw them.

In this network a few people have hundreds of contacts, and the infection survives with a rate that is too low for a network where everybody has six:

<img width="560" alt="Fraction of infected people against the infection rate for the two networks. The one with very connected people begins at 0.07 and the other at 0.2" src="docs/images/epidemic.png">

## Models

| Model | What it is | Reference |
|---|---|---|
| `Kuramoto` | clocks that synchronize | [1] |
| `PowerGrid` | generators and consumers of electricity | [2] |
| `FitzHughNagumo` | simple neurons with electrical synapses | [3] |
| `HodgkinHuxley` | neurons with their real currents and voltages | [4] |
| `LotkaVolterra` | species that eat or help each other | [5] |
| `Epidemic` | infections without immunity | [6] |
| `SIR` | infections with immunity, for some time or for ever | [17] |
| `SEIR` | infections that wait before they pass to others | [18] |
| `Rumor` | news that people tell until everybody knows them | [19] |
| `Voter` | opinions that people copy | [7] |
| `Languages` | two languages that compete | [8] |
| `Hopfield` | neurons that remember patterns | [9] |

The first five are a `Flow`, with quantities that change continuously. `SIR`, `SEIR` and `Rumor` are `Stages`, with nodes that go at random between several states, and the others are a `Switch`, with only two. The parameters can be a number, or one for each node.

## Your own model

```python
from dataclasses import dataclass
from netdyn import Flow, Stages, Switch


class Heat(Flow):
    variables = ("temperature",)

    def node(self, temperature, total):  # total is the sum over the links
        return total - 0.1 * temperature

    def link(self, own, other):
        return other - own


@dataclass(frozen=True)
class Fashion(Switch):
    friends: float = 2

    def rates(self, total, strength):  # total is the sum of the links from nodes in the state one
        return total >= self.friends, 0.1  # rates to begin and to stop


class Forest(Stages):
    states = ("tree", "fire", "ash")

    def rates(self, total, strength):  # total has the sum of the links from each state
        return {("tree", "fire"): 3 * total["fire"], ("fire", "ash"): 1}


simulate(Heat(), nx.path_graph(5), time=10, start=[100, 0, 0, 0, 0])
simulate(Fashion(friends=3), people, time=10, start=0.2)
simulate(Forest(), nx.grid_graph((50, 50)), time=10, start={"fire": 0.01})["ash"]
```

## An epidemic with real contacts

In a conference, 403 people had sensors that measured who was face to face with whom [20]. A `Calendar` has the contacts of each day, and the nights without contacts. Who should get a vaccine first?

```python
from netdyn import SEIR, Calendar

week = Calendar([(people, 1 / 3), (None, 2 / 3)])  # together during 8 hours of each day
run = simulate(SEIR(infection=2, onset=1, recovery=0.5), week, time=30, start={"infected": 0.01})
run["infected"].sum(-1)  # people with the infection at each time
```

<img width="860" alt="Mean number of infections against the fraction of people with a vaccine. With 10 % of the people it goes from 83 to 56 if they are random, to 38 if a random person names them, and to 8 if they are the ones who spend more time with others" src="docs/images/vaccine.png">

A vaccine for the 10 % of the people who spend more time with others does more than a vaccine for 40 % at random. If nobody knows the contacts, there is a trick [21]: ask random people for somebody that they meet, and give it to that person. This is [`vaccine.py`](examples/vaccine.py).

The authors of the experiment published 5000 simulations of an epidemic with these contacts [20]. [`conference.py`](benchmarks/conference.py) repeats them:

| | `netdyn` | Published |
|---|---|---|
| The first person infects nobody | 48.2 % | 46.4 % |
| More than 40 infections | 34.5 % | 35.2 % |
| Mean number of infections in that case | 204 | 210 |
| The same three, if all the contacts have the same duration | 42.4 %, 45.6 %, 284 | 41.7 %, 46.3 %, 285 |

The paper does not say at what time the epidemic begins. Here it is at midnight. If it begins with the first contact of the day, the first number is near 40 %, and the size of the large epidemics is the same.

## Find the links

Often we can measure the nodes, but nobody knows the links: neurons, genes, machines. `find_links` finds them from the signals, with their directions. It does not need the equations of the nodes.

```python
from netdyn import Kuramoto, find_links

truth = nx.gnp_random_graph(20, 0.15, seed=1, directed=True)
clocks = Kuramoto(np.random.default_rng(1).normal(size=20), coupling=0.1)
run = simulate(clocks, truth, time=np.linspace(0, 300, 3001), seed=1)

links = find_links(run["phase"], link=clocks.link)
links.matrix(false=0.01)  # the 60 links, and a false one
links.score  # how many errors each one is away from zero
```

Without `link`, it looks for an effect that is proportional to the signal of the other node.

This is a real experiment [15]: 28 chaotic electronic circuits with 42 wires, and a measurement of one second of their voltages. The authors made 20 networks and published the wires of each one. How well does a method separate the pairs with a wire from the others? An area under the ROC curve of 1 is perfect, and 0.5 is chance:

| Mean of the 20 networks | `netdyn` | Published [16] |
|---|---|---|
| Weak coupling, 0.01 | 0.988 | 0.70 |
| Strong coupling, 0.1 | 0.992 | 0.92 |

The errors that remain are interesting. If each circuit keeps its largest scores, as many as wires it has, 543 of the 560 circuits receive exactly the wires of the file. In 11 of the others a wire brings the signal of a different circuit, and two independent measurements agree. In the last 6 a wire has no signal, and 5 of them go to the same circuit. So the most probable reason is not the method, but how somebody connected those wires. This is the network 2:

<img width="860" alt="The wires of the second network. Three wires to the circuit 5 come from the circuits 13, 18 and 20, and not from 12, 15 and 17. Their scores are between 13 and 29, and the ones of the pairs without a wire are below 5" src="docs/images/circuits.png">

[`circuits.py`](benchmarks/circuits.py) downloads the data and repeats everything.

## Equilibrium and stability

`equilibrium` finds a state that does not change, and how fast the small disturbances grow or disappear. PyTorch makes the derivatives, so it also works with your models.

A neuron of the squid is quiet with a small current. When does it begin to fire without end?

```python
from netdyn import HodgkinHuxley, equilibrium

alone = np.zeros((1, 1))
equilibrium(HodgkinHuxley(current=9.7), alone).stable  # True
equilibrium(HodgkinHuxley(current=9.8), alone).stable  # False, and the paper [10] says 9.78
```

The example [`blackout.py`](examples/blackout.py) begins in the equilibrium of a power grid and removes each line. The grid does not survive without the red ones:

<img width="860" alt="A power grid with 10 of its 56 lines in red, and the frequency of its machines after one of them fails: some consumers stop following the others" src="docs/images/blackout.png">

## Gradients

The result of a `Flow` has a gradient with respect to the parameters and the links. How much does the synchrony grow with the coupling?

```python
import torch
from netdyn import Kuramoto, order_parameter

coupling = torch.tensor(0.1, requires_grad=True)
clocks = Kuramoto(frequency=torch.linspace(-0.5, 0.5, 100), coupling=coupling)
run = simulate(clocks, nx.watts_strogatz_graph(100, 6, 0.2, seed=1), time=20, seed=1)
order_parameter(run["phase"][-1]).backward()
coupling.grad  # 0.468
```

## Accuracy

| | `netdyn` | Known | Source of the known value |
|---|---|---|---|
| Synchrony of `Kuramoto` with twice the critical coupling | 0.705(10) | 0.7071 | exact [1] |
| Current at which `HodgkinHuxley` cannot rest | 9.775 µA/cm² | 9.78 µA/cm² | calculation [10] |
| Strongest interactions of a stable ecosystem | 0.1003(3) | 0.1000 | theory [5] |
| Threshold of an epidemic in a square lattice | 0.4122(3) | 0.41219 | simulation [11] |
| Threshold if everybody has six random contacts | 0.2025(5) | 0.2026 | simulation [12] |
| People without the infection after an epidemic with immunity, with four random contacts | 0.2295(6) | 0.2294 | exact [22] |
| Links between different opinions, with four neighbours | 0.3331(1) | 0.3333 | theory [13] |
| Similarity to a pattern in a memory with 50 | 0.9647(10) | 0.9662 | theory [14] |

The number in brackets is the error of the last digits. The rows are from [`known.py`](benchmarks/known.py), which explains the sizes and the parameters. The tests also compare all the models with exact results in small networks.

## Speed

Networks of 100000 nodes with eight links for each one, in a laptop:

| | Processor | Graphics card |
|---|---|---|
| 20 epidemics, for 20 times the duration of the infection | 6.8 s | 1.2 s |
| `FitzHughNagumo` neurons, for a time of 50 | 5.7 s | 0.7 s |

The processor has 16 threads and the card is an NVIDIA RTX PRO 2000. With less than about 10000 nodes the processor is faster.

## Limits

- Only the first variable of a `Flow` goes through the links, and it arrives without a delay.
- There is no noise in a `Flow`.
- The time until a change of a node has an exponential distribution, so all the infections do not last the same.
- `find_links` needs signals that are different. If the nodes move together, one of them has information about another one also without a link. With 28 neurons in the same rhythm and a noise of 2 %, most of the links that it finds are false.
- `equilibrium` works with dense matrices, up to some thousands of variables.
- In a network where everybody has a link to everybody, a `Switch` or `Stages` changes one node after another, and it is slow.

[EoN](https://github.com/springer-math/Mathematics-of-Epidemics-on-Networks) has more models of epidemics, [Brian](https://briansimulator.org/) more models of neurons, and [NetworkDynamics.jl](https://github.com/JuliaDynamics/NetworkDynamics.jl) more kinds of links, in Julia.

## Examples

The [notebook](examples/netdyn.ipynb) has a short tour, and it also works [in the browser](https://colab.research.google.com/github/Alisama20/netdyn/blob/main/examples/netdyn.ipynb). [`overview.py`](examples/overview.py), [`epidemic.py`](examples/epidemic.py), [`vaccine.py`](examples/vaccine.py) and [`blackout.py`](examples/blackout.py) make the pictures of this page. They need Matplotlib: `pip install "netdyn[examples]"`.

[The method](docs/method.md) explains the equations and the algorithms.

## Contributing

Bugs, questions and new models are welcome in the [issues](https://github.com/Alisama20/netdyn/issues). A new model needs its paper and a known result to compare with. See [CONTRIBUTING.md](CONTRIBUTING.md).

## References

1. Y. Kuramoto, in *International Symposium on Mathematical Problems in Theoretical Physics*, 420 (1975).
2. G. Filatrella, A. H. Nielsen and N. F. Pedersen, *European Physical Journal B* **61**, 485 (2008).
3. R. FitzHugh, *Biophysical Journal* **1**, 445 (1961).
4. A. L. Hodgkin and A. F. Huxley, *Journal of Physiology* **117**, 500 (1952).
5. R. M. May, *Nature* **238**, 413 (1972).
6. R. Pastor-Satorras and A. Vespignani, *Physical Review Letters* **86**, 3200 (2001).
7. R. A. Holley and T. M. Liggett, *Annals of Probability* **3**, 643 (1975).
8. D. M. Abrams and S. H. Strogatz, *Nature* **424**, 900 (2003).
9. J. J. Hopfield, *Proceedings of the National Academy of Sciences* **79**, 2554 (1982).
10. J. Guckenheimer and R. A. Oliva, *SIAM Journal on Applied Dynamical Systems* **1**, 105 (2002).
11. T. Vojta, A. Farquhar and J. Mast, *Physical Review E* **79**, 011111 (2009).
12. A. S. Mata and S. C. Ferreira, *Europhysics Letters* **103**, 48003 (2013).
13. F. Vazquez and V. M. Eguíluz, *New Journal of Physics* **10**, 063011 (2008).
14. D. J. Amit, H. Gutfreund and H. Sompolinsky, *Physical Review Letters* **55**, 1530 (1985).
15. V. Vera-Ávila, R. Sevilla-Escoboza, A. A. Lozano-Sánchez, R. R. Rivera-Durán and J. M. Buldú, *Data in Brief* **28**, 105012 (2020). The data are in [Zenodo](https://doi.org/10.5281/zenodo.3521009).
16. S. Li, B. Singhal and J.-S. Li, [arXiv:2310.15990](https://arxiv.org/abs/2310.15990) (2023). The values are the means of its Figure 6, read from the picture.
17. W. O. Kermack and A. G. McKendrick, *Proceedings of the Royal Society A* **115**, 700 (1927).
18. R. M. Anderson and R. M. May, *Infectious Diseases of Humans*, Oxford University Press (1991).
19. D. J. Daley and D. G. Kendall, *Nature* **204**, 1118 (1964).
20. J. Stehlé et al., *BMC Medicine* **9**, 87 (2011). The public data are from M. Génois and A. Barrat, *EPJ Data Science* **7**, 11 (2018), in [SocioPatterns](http://www.sociopatterns.org/datasets/sfhh-conference-data-set/).
21. R. Cohen, S. Havlin and D. ben-Avraham, *Physical Review Letters* **91**, 247901 (2003).
22. J. C. Miller, A. C. Slim and E. M. Volz, *Journal of the Royal Society Interface* **9**, 890 (2012).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Physics of Complex Networks and Interdisciplinary Applications* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain.

## License

[MIT](LICENSE)
