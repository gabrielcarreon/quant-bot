# Lab results: trial sets L1 and L2

Run 30 December 2026 under `PREREG_L1_lab.md`. 2019-12-07 to 2024-07-05; later data is untouched.

**Outcome: no player survived.**

| Player | Trades | Win rate | Before costs | Costs | After costs | t (need 2.24) | Beats random players | First half / second half |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| breakout | 3832 | 41% | -0.021R | 0.058R | -0.084R | -4.07 | 1% | -0.036 / -0.128 |
| snapback | 1968 | 45% | -0.071R | 0.058R | -0.125R | -4.17 | 0% | -0.159 / -0.096 |
| funding | 1902 | 49% | +0.024R | 0.051R | -0.016R | -0.57 | 94% | -0.036 / +0.005 |
| strength | 6192 | 45% | +0.011R | 0.056R | -0.045R | -5.72 | 88% | -0.036 / -0.052 |
| random | 5281 | 45% | -0.001R | 0.058R | -0.059R | -5.04 | control | -0.050 / -0.067 |
| follow | 1926 | 45% | +0.086R | 0.058R | +0.023R | 0.71 | 99% | +0.075 / -0.021 |

Figures are averages per trade. The random control earned almost exactly zero before costs, which supports the simulator.

## Lessons

- Costs of about 0.06R per trade are larger than any edge found in L1.
- Snapback lost money before costs: sudden large moves tended to continue. The reversed version (follow, L2) beat 99% of random players but earned its profit in 2020 and 2021 and was not significant (t = 0.71). It was derived from this same data, so only new paper trades can support it.
- Funding was the best of the original four and still did not cover its costs.
