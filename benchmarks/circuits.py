"""Find the wires between 28 chaotic circuits from their voltages.

The data are the experiment of V. Vera-Avila et al., Data in Brief 28, 105012 (2020), with 20
networks (https://doi.org/10.5281/zenodo.3521009, license CC BY 4.0). Each network is a file of
1 GB, and this script downloads only the two measurements that it needs, 11 MB for each network.
The published results for the same data are from Figure 6 of B. Singhal et al., arXiv:2310.15990.

It needs py7zr: `uv run --with py7zr python benchmarks/circuits.py`. To use only some networks,
write their numbers after the name of the script.
"""

import io
import json
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import netdyn as nd

RECORD = "https://zenodo.org/api/records/3521009"
FOLDER = Path(tempfile.gettempdir()) / "netdyn-circuits"
IMAGE = Path(__file__).parents[1] / "docs" / "images" / "circuits.png"
PIECE = 2**20


class Remote(io.RawIOBase):
    """A file in the web that downloads only the parts that somebody reads."""

    def __init__(self, url, size):
        """Begin without data."""
        self.url, self.size, self.place, self.pieces = url, size, 0, {}

    def readable(self):
        """Say yes."""
        return True

    def seekable(self):
        """Say yes."""
        return True

    def tell(self):
        """Return the place."""
        return self.place

    def seek(self, offset, whence=0):
        """Change the place."""
        self.place = offset + (0, self.place, self.size)[whence]
        return self.place

    def readinto(self, buffer):
        """Read from the place, up to the end of a piece."""
        number, start = divmod(self.place, PIECE)
        if self.place >= self.size:
            return 0
        if number not in self.pieces:
            last = min((number + 1) * PIECE, self.size) - 1
            span = {"Range": f"bytes={number * PIECE}-{last}"}
            with urllib.request.urlopen(urllib.request.Request(self.url, headers=span)) as answer:
                self.pieces[number] = answer.read(PIECE)
        data = self.pieces[number][start : start + len(buffer)]
        buffer[: len(data)] = data
        self.place += len(data)
        return len(data)


def download(network, sizes):
    """Get the measurements of a network with the couplings 0.01 and 0.1."""
    import py7zr

    folder = FOLDER / str(network)
    names = ["ST_1_1.dat", "ST_10_1.dat"]
    if not all((folder / name).exists() for name in names):
        key = f"R{network}.7z"
        remote = Remote(f"{RECORD}/files/{key}/content", sizes[key])
        with py7zr.SevenZipFile(io.BufferedReader(remote, PIECE)) as archive:
            archive.extract(folder, names)
    return [np.loadtxt(folder / name) for name in names]


def wires(network):
    """Return the matrix with the wires of a network."""
    path = FOLDER / "Structure.zip"
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{RECORD}/files/Structure.zip/content") as answer:
            path.write_bytes(answer.read())
    with zipfile.ZipFile(path) as archive:
        text = archive.read(f"Structure/Net_{network}.dat").decode()
    one, two = np.loadtxt(io.StringIO(text), dtype=int).T - 1
    matrix = np.zeros((28, 28), bool)
    matrix[one, two] = matrix[two, one] = True
    return matrix


def area(score, truth):
    """Return the probability that a wire has a larger score than a pair without one."""
    rank, count = rankdata(score), truth.sum()
    return (rank[truth].sum() - count * (count + 1) / 2) / (count * (~truth).sum())


def strongest(score, truth):
    """Return the wires to each circuit with the largest scores, as many as in the file."""
    found = np.zeros_like(truth)
    for node, count in enumerate(truth.sum(1)):
        found[node, np.argsort(-score[node])[:count]] = True
    return found


def compare(network, scores, truth):
    """Print the circuits that have other wires, and return their number."""
    found = strongest(scores[1], truth)
    others = np.flatnonzero((found != truth).any(1))
    for node in others:
        line = f"network {network:2}, wires to the circuit {node + 1}:"
        for name, some in ((" in the file", truth & ~found), (" found", found & ~truth)):
            line += name
            for k in np.flatnonzero(some[node]):
                line += f" {k + 1} (scores {scores[0][node, k]:.0f} and {scores[1][node, k]:.0f})"
        print(line)
    return len(others)


def draw(scores, truth):
    """Draw the wires of a network, and the scores of all the pairs."""
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.8), width_ratios=(1, 1.1))
    angle = 2 * np.pi * np.arange(28) / 28
    x, y = np.sin(angle), np.cos(angle)
    found = strongest(scores, truth)
    kinds = [
        (found & truth, "#b8c0c8", 0.8, "in both"),
        (truth & ~found, "#d1495b", 1.8, "only in the file"),
        (found & ~truth, "#00798c", 1.8, "only in the signals"),
    ]
    for pairs, color, width, label in kinds:
        style = {"color": color, "lw": width, "shrinkA": 5, "shrinkB": 5}
        for to, start in np.argwhere(pairs):
            arrow = {"arrowstyle": "-|>", "mutation_scale": 7, **style}
            arrow["connectionstyle"] = "arc3,rad=0.12"
            left.annotate("", (x[to], y[to]), (x[start], y[start]), arrowprops=arrow)
        left.plot([], [], color=color, lw=2, label=label)
    left.scatter(x, y, s=70, color="#2b2d42", zorder=3)
    for k in range(28):
        left.text(1.12 * x[k], 1.12 * y[k], k + 1, ha="center", va="center", fontsize=8)
    left.set(aspect="equal", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))
    left.axis("off")
    left.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=3)
    left.set_title("Wires between 28 circuits", fontsize=11)
    edges = np.arange(-4, 34)
    pairs = ~np.eye(28, dtype=bool)
    right.hist(scores[pairs & ~truth], edges, color="#00798c", label="without a wire in the file")
    right.hist(scores[truth], edges, color="#9aa5b1", alpha=0.8, label="with a wire in the file")
    right.set(yscale="log", ylim=(0.7, 400), xlabel="score (errors away from zero)")
    right.set_ylabel("pairs of circuits")
    right.annotate(
        "the pairs at 13, 23, 24 and 29\nare wires from other circuits",
        (23.5, 2.2),
        (18.5, 40),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "#2b2d42"},
    )
    right.legend(frameon=False, fontsize=8)
    right.spines[["top", "right"]].set_visible(False)
    right.set_title("Score of each pair", fontsize=11)
    figure.tight_layout()
    figure.savefig(IMAGE, dpi=150)


def main():
    with urllib.request.urlopen(RECORD) as answer:
        sizes = {file["key"]: file["size"] for file in json.load(answer)["files"]}
    networks = [int(text) for text in sys.argv[1:]] or range(1, 21)
    pairs = ~np.eye(28, dtype=bool)
    areas, other = [], 0
    with ThreadPoolExecutor(3) as pool:
        for network, signals in zip(
            networks, pool.map(lambda number: download(number, sizes), networks), strict=True
        ):
            truth = wires(network)
            # The first samples have the start of the filter of the instrument.
            scores = [nd.find_links(signal[300:]).score.numpy() for signal in signals]
            areas.append([area(np.abs(score)[pairs], truth[pairs]) for score in scores])
            print(f"network {network:2}, areas", np.round(areas[-1], 3), flush=True)
            other += compare(network, scores, truth)
            if network == 2:
                draw(scores[1], truth)
    low, high = np.mean(areas, 0)
    print(f"mean area {low:.3f} with the coupling 0.01 (published 0.70)")
    print(f"mean area {high:.3f} with the coupling 0.1 (published 0.92)")
    print(f"{28 * len(areas) - other} of {28 * len(areas)} circuits have the wires of the file")


if __name__ == "__main__":
    main()
