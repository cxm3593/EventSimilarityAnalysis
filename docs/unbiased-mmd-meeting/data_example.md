# Real data: A, B, C in an F1 window

Same quantities as the toy problem, from one real window: F1, first rotation, the 5 ms window starting at 986,159 µs (window 196 of 392). $X$ is this window with $m = 8257$ events; $Y$ is built from it by each perturbation, exactly as in the overnight run. The standard MMD² matches the recorded value of the original run in every row.

## Symbols

| Symbol | Meaning |
|---|---|
| $m$, $n$ | number of events in $X$ and $Y$ |
| matched pair | an event of $X$ and its own perturbed copy in $Y$ |
| $A$ | mean similarity between two different events of $X$ |
| $B$ | mean similarity between two different events of $Y$ |
| $C$ standard | mean similarity over all $m \times n$ pairs between $X$ and $Y$ |
| $C$ unbiased | the same, with the matched pairs left out |
| $\kappa$ | mean similarity of the matched pairs |

$$\mathrm{MMD}^2 = A + B - 2C$$

## 3-pixel kernel (as in the toy problem)

$A$, $B$, $C$ and MMD² in units of $10^{-6}$.

| Perturbation | $n$ | $A$ | $B$ | $C$ standard | $C$ unbiased | $\kappa$ | MMD² standard | MMD² unbiased |
|---|---|---|---|---|---|---|---|---|
| None (copy) | 8257 | 263.7 | 263.7 | 384.8 | 263.7 | 1.000 | **−242.2** | **0.0** |
| Translation 1 px | 8257 | 263.7 | 263.7 | 364.0 | 260.2 | 0.857 | **−200.4** | **+7.1** |
| Translation 3 px | 8257 | 263.7 | 263.7 | 263.1 | 232.8 | 0.250 | +1.4 | +61.9 |
| Translation 9 px | 8257 | 263.7 | 263.7 | 132.7 | 132.7 | 0.000 | +262.2 | +262.1 |
| Jitter 2 px | 8257 | 263.7 | 252.2 | 357.1 | 257.7 | 0.821 | **−198.3** | **+0.5** |
| Jitter 6 px | 8257 | 263.7 | 191.5 | 251.2 | 217.9 | 0.275 | **−47.1** | **+19.4** |
| Jitter 16 px | 8257 | 263.7 | 96.2 | 129.9 | 124.8 | 0.042 | +100.2 | +110.4 |
| Subsampling 75% | 6193 | 263.7 | 264.7 | 385.5 | 264.4 | 1.000 | **−242.6** | **−0.4** |
| Subsampling 50% | 4128 | 263.7 | 261.0 | 384.5 | 263.4 | 1.000 | **−244.2** | **−2.1** |
| Subsampling 25% | 2064 | 263.7 | 258.4 | 385.3 | 264.2 | 1.000 | **−248.5** | **−6.4** |

## 1-pixel translation, all three kernels

$A$, $C$ and MMD² in units of $10^{-6}$; $B = A$ because translation keeps every pairwise distance within the window. The distance is $\sqrt{\max(\mathrm{MMD}^2, 0)}$.

| Kernel | $A$ | $C$ standard | $C$ unbiased | $\kappa$ | MMD² standard | MMD² unbiased | Distance standard | Distance unbiased |
|---|---|---|---|---|---|---|---|---|
| 3 px | 263.7 | 364.0 | 260.2 | 0.857 | −200.4 | +7.1 | 0 | 0.0027 |
| 15 px | 11,789.7 | 11,873.7 | 11,754.8 | 0.994 | −168.0 | +69.9 | 0 | 0.0084 |
| 75 px | 158,039.2 | 158,116.3 | 158,014.4 | 1.000 | −154.3 | +49.6 | 0 | 0.0070 |

## What the tables show

- **Same pattern as the toy problem.** The matched pairs (similarity $\kappa$ up to 1) are far more similar than unrelated pairs ($C$ unbiased, about $0.00026$ for the 3-px kernel), so they raise $C$ above $A$ and $B$.
- **The drop is about $2/m$.** With every event matched, it is $2(\kappa - C_{\text{unbiased}})/m$, which for $\kappa = 1$ and $m = 8257$ is $242 \times 10^{-6}$, as in the "None" row.
- **At small perturbations the drop is larger than the difference itself.** At 1 px, the unbiased MMD² is $7.1 \times 10^{-6}$ against a drop of $208 \times 10^{-6}$, so the standard estimate is negative and the reported distance is 0.
- **The drop fades once the move exceeds the kernel width,** because $\kappa$ falls: at 9 px of translation, $\kappa = 0$ for the 3-px kernel and the two estimators agree.
- **A large kernel keeps the drop much longer.** For the 75-px kernel $\kappa$ stays near 1, so even at 16 px of jitter the standard MMD² is negative ($-130.5$) while the unbiased one is $+68.9$.
- **Subsampling: the drop is the same at every fraction,** because every kept event is an exact copy ($\kappa = 1$). The unbiased estimate stays close to zero, and across the three windows and kernels it falls on both sides of zero ($-167$ to $+23 \times 10^{-6}$), as expected when the distribution does not change.

All three windows (98, 196, 293) and all three kernels are in `data_example_f1.csv`; the other two windows show the same pattern (a drop of 241 to $247 \times 10^{-6}$ at zero translation).

Script: `analysis/unbiased_mmd_data_example.py`.
