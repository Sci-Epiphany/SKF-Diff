# Grid-specific PCA residual-head sensitivity

Lower is better. Each run uses 1,000 optimizer steps, batch 1, 50 fixed calibration cases, and one residual node head trained from zero on the frozen observation pyramid.

| Grid | Runs | Complex PSF L1 | Complex operator | All PSF L1 | All operator | Seconds/run | Peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4x4 | 2 | 1.412292 | 0.038111 | 1.308134 | 0.033977 | 21.7 | 306.6 |
| 8x8 | 2 | 0.909348 | 0.089441 | 0.595334 | 0.057389 | 21.5 | 385.2 |
| 16x16 | 2 | 1.291780 | 0.161453 | 1.210881 | 0.136336 | 21.4 | 564.9 |

## Paired results versus 8x8 at the same seed

- g4_minus_g8_seed20261211_kernel_l1: 0.689896, 95% [0.576011, 0.800602], n=50
- g4_minus_g8_seed20261211_operator_relative: -0.025717, 95% [-0.047146, -0.005998], n=50
- g4_minus_g8_seed20261212_kernel_l1: 0.735703, 95% [0.623958, 0.841879], n=50
- g4_minus_g8_seed20261212_operator_relative: -0.021107, 95% [-0.042146, -0.002119], n=50
- g16_minus_g8_seed20261211_kernel_l1: 0.602551, 95% [0.502669, 0.702657], n=50
- g16_minus_g8_seed20261211_operator_relative: 0.079820, 95% [0.068563, 0.091359], n=50
- g16_minus_g8_seed20261212_kernel_l1: 0.628543, 95% [0.531664, 0.725196], n=50
- g16_minus_g8_seed20261212_operator_relative: 0.078075, 95% [0.066606, 0.090066], n=50
