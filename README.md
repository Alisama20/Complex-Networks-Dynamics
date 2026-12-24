# netdyn

[![CI](https://github.com/Alisama20/netdyn/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/netdyn/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/netdyn)](https://pypi.org/project/netdyn/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/netdyn/blob/main/examples/netdyn.ipynb)

**What happens in a network: epidemics, neurons, opinions, ecosystems and power grids, with PyTorch.**

Give it a graph of [NetworkX](https://networkx.org/) or a matrix, and choose what each node does. `netdyn` simulates it on the processor or on a graphics card, finds the states of equilibrium, and says whether they are stable.

<img width="860" alt="An infection in a network of people, clocks that synchronize with their neighbours, a signal that travels between neurons, and a memory that repairs a damaged picture of a heart" src="docs/images/overview.png">

- **Nine models** ready to use, each one with its paper.
- **Your own model** in a few lines: what a node does, and what goes through a link.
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
| `Voter` | opinions that people copy | [7] |
| `Languages` | two languages that compete | [8] |
| `Hopfield` | neurons that remember patterns | [9] |

The first five are a `Flow`, with quantities that change continuously, and the others are a `Switch`, with nodes that go at random between two states. The parameters can be a number, or one for each node.

## Your own model

```python
from dataclasses import dataclass
from netdyn import Flow, Switch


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


simulate(Heat(), nx.path_graph(5), time=10, start=[100, 0, 0, 0, 0])
simulate(Fashion(friends=3), people, time=10, start=0.2)
```

## Equilibrium and stability

`equilibrium` finds a state that does not change, and how fast the small disturbances grow or disappear. PyTorch makes the derivatives, so it also works with your models.

A neuron of the squid is quiet with a small current. When does it begin to fire without end?

```python
import numpy as np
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

- The nodes of a `Switch` have two states, so there is no immunity after an infection yet.
- Only the first variable of a `Flow` goes through the links, and it arrives without a delay.
- There is no noise in a `Flow`.
- The links do not change with the time.
- `equilibrium` works with dense matrices, up to some thousands of variables.
- In a network where everybody has a link to everybody, a `Switch` changes one node after another, and it is slow.

[EoN](https://github.com/springer-math/Mathematics-of-Epidemics-on-Networks) has more models of epidemics, [Brian](https://briansimulator.org/) more models of neurons, and [NetworkDynamics.jl](https://github.com/JuliaDynamics/NetworkDynamics.jl) more kinds of links, in Julia.

## Examples

The [notebook](examples/netdyn.ipynb) has a short tour, and it also works [in the browser](https://colab.research.google.com/github/Alisama20/netdyn/blob/main/examples/netdyn.ipynb). [`overview.py`](examples/overview.py), [`epidemic.py`](examples/epidemic.py) and [`blackout.py`](examples/blackout.py) make the pictures of this page. They need Matplotlib: `pip install "netdyn[examples]"`.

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

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Physics of Complex Networks and Interdisciplinary Applications* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain.

## License

[MIT](LICENSE)
