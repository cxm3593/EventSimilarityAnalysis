"""Toy problem: why matched pairs make the standard unbiased MMD negative.

Four events X in the image plane (one time stamp, so only x and y matter), the 3-pixel
kernel of the paper, and two perturbed windows Y built from X:

- copy:  Y = X, so the true MMD is 0;
- shift: Y = X moved by (1, 1) px, the paper's 1-pixel translation per axis.

For each case it prints A, B, C under the standard estimator and with the matched pairs
(event i of X with event i of Y) left out of C, and draws one figure:
the points with their matched pairs, and the cross-similarity table k(x_i, y_j) with the
matched pairs outlined.

    python analysis/unbiased_mmd_toy_problem.py docs/unbiased-mmd-meeting
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

X = np.array([(0, 0), (2, 1), (1, 3), (3, 3)], dtype=float)
HALF_DISTANCE_PX = 3.0  # the kernel's similarity is 1/2 at this distance
GAMMA = np.log(2) / HALF_DISTANCE_PX ** 2
CASES = {"copy": (0.0, 0.0), "shift": (1.0, 1.0)}
CASE_TITLES = {"copy": "Copy: Y = X", "shift": "Shift: Y = X + (1, 1) px"}
X_COLOUR, Y_COLOUR, MATCH_COLOUR = "#1f4e8c", "#e07b28", "#c0392b"


def kernel(a, b):
    return np.exp(-GAMMA * ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def terms(x, y):
    m, n = len(x), len(y)
    kxx, kyy, kxy = kernel(x, x), kernel(y, y), kernel(x, y)
    a = (kxx.sum() - m) / (m * (m - 1))
    b = (kyy.sum() - n) / (n * (n - 1))
    c_standard = kxy.sum() / (m * n)
    c_unbiased = (kxy.sum() - np.trace(kxy)) / (m * n - n)  # matched pairs: i with i
    return dict(A=a, B=b, C_standard=c_standard, C_unbiased=c_unbiased,
                kappa=np.trace(kxy) / n,
                mmd2_standard=a + b - 2 * c_standard,
                mmd2_unbiased=a + b - 2 * c_unbiased), kxy


def draw(out_path):
    figure, axes = plt.subplots(2, 2, figsize=(9, 8.2), gridspec_kw=dict(width_ratios=[1, 1.05]))
    for row, (name, shift) in enumerate(CASES.items()):
        y = X + np.array(shift)
        values, kxy = terms(X, y)

        ax = axes[row, 0]
        for i, (p, q) in enumerate(zip(X, y)):
            ax.plot([p[0], q[0]], [p[1], q[1]], color=MATCH_COLOUR, lw=1.6, zorder=1)
            ax.annotate(f"{i + 1}", p, xytext=(-11, -11), textcoords="offset points",
                        color=X_COLOUR, fontsize=10)
        ax.scatter(X[:, 0], X[:, 1], s=90, color=X_COLOUR, zorder=2, label="X (reference)")
        ax.scatter(y[:, 0], y[:, 1], s=170, facecolors="none", edgecolors=Y_COLOUR, lw=2,
                   zorder=3, label="Y (perturbed)")
        ax.plot([], [], color=MATCH_COLOUR, lw=1.6, label="matched pair")
        ax.set_xlim(-1.5, 5)
        ax.set_ylim(-1.5, 5)
        ax.set_aspect("equal")
        ax.set_xticks(range(-1, 6))
        ax.set_yticks(range(-1, 6))
        ax.grid(color="#dddddd", lw=0.6)
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        ax.set_title(CASE_TITLES[name], fontsize=12)
        if row == 0:
            ax.legend(loc="upper left", fontsize=9, framealpha=0.95)

        ax = axes[row, 1]
        ax.imshow(kxy, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(X)):
            for j in range(len(y)):
                ax.text(j, i, f"{kxy[i, j]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if kxy[i, j] > 0.6 else "#222222")
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor=MATCH_COLOUR, lw=2.4))
        ticks = range(len(X))
        ax.set_xticks(ticks, [f"$y_{j + 1}$" for j in ticks])
        ax.set_yticks(ticks, [f"$x_{i + 1}$" for i in ticks])
        ax.set_title(
            "Cross similarities $k(x_i, y_j)$\n"
            f"C standard = {values['C_standard']:.3f}, without matched = {values['C_unbiased']:.3f}",
            fontsize=11)
    figure.suptitle("Toy problem: 4 events, 3-pixel kernel (similarity 1/2 at 3 px)", fontsize=13)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, shift in CASES.items():
        values, kxy = terms(X, X + np.array(shift))
        print(name, " ".join(f"{key}={value:.4f}" for key, value in values.items()))
        print(np.array2string(kxy, precision=4))
    within = kernel(X, X)
    print("within-X similarities\n", np.array2string(within, precision=4))
    path = args.out_dir / "toy_problem.png"
    draw(path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
