# Toy problem: why the standard MMD goes negative in the perturbation study

![Toy problem](toy_problem.png)

## Setup

- **Reference window $X$:** 4 events at $(0,0)$, $(2,1)$, $(1,3)$, $(3,3)$ px, all at the same time.
- **Perturbed window $Y$:** built from $X$, so event $i$ of $Y$ is the perturbed copy of event $i$ of $X$.
  - **Copy:** $Y = X$. The true MMD is 0.
  - **Shift:** $Y = X + (1, 1)$ px, the paper's 1-pixel translation per axis.
- **Kernel:** the paper's 3-pixel kernel, $k(u,v) = \exp(-\gamma\|u-v\|^2)$ with $\gamma = \ln 2 / 3^2$, so the similarity is 1 for identical events and 1/2 at 3 px.

## Symbols

| Symbol | Meaning |
|---|---|
| $x_i$, $y_j$ | event $i$ of $X$, event $j$ of $Y$ |
| $m$, $n$ | number of events in $X$ and $Y$ (here 4 and 4) |
| matched pair | $x_i$ and its own copy $y_i$ (red boxes in the figure) |
| $A$ | mean similarity between two different events of $X$ |
| $B$ | mean similarity between two different events of $Y$ |
| $C$ | mean similarity between an event of $X$ and an event of $Y$ |
| $\kappa$ | mean similarity of the matched pairs |

## The terms

$$\mathrm{MMD}^2 = A + B - 2C$$

$$A = \frac{1}{m(m-1)} \sum_{i \ne i'} k(x_i, x_{i'}), \qquad B = \frac{1}{n(n-1)} \sum_{j \ne j'} k(y_j, y_{j'})$$

$$C_{\text{standard}} = \frac{1}{mn} \sum_{i,j} k(x_i, y_j) \quad \text{(all 16 cells)}$$

$$C_{\text{unbiased}} = \frac{1}{mn - n} \sum_{i \ne j} k(x_i, y_j) \quad \text{(12 cells, red boxes left out)}$$

## Result

| Case | $A$ | $B$ | $\kappa$ | $C$ standard | $C$ unbiased | MMD² standard | MMD² unbiased |
|---|---|---|---|---|---|---|---|
| Copy | 0.582 | 0.582 | 1.000 | 0.686 | 0.582 | **−0.209** | **0.000** |
| Shift (1, 1) px | 0.582 | 0.582 | 0.857 | 0.631 | 0.555 | **−0.098** | **+0.053** |

## Why

- **The matched pairs are the most similar cells.** Their similarity is 1.00 (copy) or 0.86 (shift), while the other cells average 0.58 and 0.56.
- **So they raise $C$.** With the matched pairs included, $C$ exceeds $A$ and $B$, and $A + B - 2C$ goes below zero.
- **Size of the drop:** $2n(\kappa - C_{\text{unbiased}})/(mn)$.
  - Copy: $2 \cdot 4 \cdot (1.000 - 0.582)/16 = 0.209$.
  - Shift: $2 \cdot 4 \cdot (0.857 - 0.555)/16 = 0.151 = 0.053 - (-0.098)$.
- **Leaving them out fixes the copy case exactly.** Without the matched pairs, $C$ averages the same kinds of pairs as $A$ and $B$, so it gives 0 for $Y = X$.
- **A small shift does not remove the problem,** because the moved copy is still close to its source ($\kappa = 0.86$).

Script: `analysis/unbiased_mmd_toy_problem.py`.
