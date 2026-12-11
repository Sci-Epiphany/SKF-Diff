# V22 PCA-DAPS experiment status

Status date: 2026-12-11 (Asia/Shanghai)

## Frozen interpretation

V22 keeps DB-DAPS as the inference framework. The image branch, outer
annealing, EFF likelihood, and coupled image/kernel correction remain active.
Only the time-conditioned full-field FKNet branch is replaced by an
observation-conditioned root-PCA/residual clean-field center. The final kernel
is still produced by the joint sampler.

The primary field representation is **root PCA plus full residual**
(`free`). Orthogonal and orthogonal-local residuals are ablations, not the
main method. This decision was made from the frozen 100-case field validation
set before any full sampler result was read.

## Completed field-representation studies

All runs use 4,000 optimizer steps, batch size 4, seed 20261211, the same
training/calibration sources, and 100 fixed validation cases.

| Variant | All kernel L1 | Complex kernel L1 | All relative operator error | Complex relative operator error |
|---|---:|---:|---:|---:|
| root PCA + full residual | **0.216245** | **0.320199** | **0.006713** | **0.010314** |
| free residual, reset head | 0.217399 | 0.322007 | 0.006820 | 0.010485 |
| 50% orthogonal + 50% local, reset head | 0.218733 | 0.324051 | 0.006921 | 0.010650 |
| 50% orthogonal, reset head | 0.218115 | 0.323100 | 0.006880 | 0.010584 |
| orthogonal residual | 0.220725 | 0.326934 | 0.007001 | 0.010768 |
| orthogonal local residual | 0.222365 | 0.329530 | 0.007190 | 0.011064 |

Conclusion: the data do not support orthogonalization as the primary design.
The full residual must be retained and reported honestly. Orthogonalization
can only appear as a negative ablation.

## Completed matched sampler and robustness studies

- Nine-case DB-DAPS, free/orthogonal/local residual, moment, fixed-field and
  blockwise comparison with five outer levels and 20 inner corrections.
- Three inference seeds for one representative case in each family.
- Two training seeds at each of 4x4, 8x8 and 16x16 with a grid-specific
  residual-head retraining budget.
- A 100-case grid, interpolation and discontinuous-field mismatch study.
- Support, coefficient-noise and one-pixel centroid perturbations.
- One frozen ImageNet-derived single-case diagnostic.

The matched sampler results show small image-quality changes, a 4.92-dB
reblurring improvement, a 0.666 reduction in PSF L1, and a centroid interval
that crosses zero. At the inherited kernel step size, final field refinement
is weak. The discontinuous-field boundary moment jump is 7.054 in the
reference and 0.191 in the prediction, so the predictor over-smooths abrupt
changes. These are retained as limitations.

## Runtime status

The corrected PCA-DAPS sampler completes a two-level smoke run with a
12.25-GB peak on the RTX 6000 Ada. It exercises the PCA center, image branch,
EFF operator, and joint correction. Smoke metrics are not scientific results.

Two interface defects were found and corrected:

1. The legacy conditioning base class rejected the overlapping EFF operator.
   The V22 conditioner now owns the required state without changing the
   immutable pipeline.
2. The metric adapter treated a legacy `[1,3,256,256]` PSF-field image as an
   `[8,8,31,31]` node tensor. Metrics now use the field representation that
   the sampler actually returns.

PCA-variant kernel diffusion times are aligned with the image annealing levels,
so no image level is repeated after reaching `t=0`.

## Remaining evidence boundaries

- No full factorial decoupling, Jacobi/Gauss-Seidel, shared-versus-separate
  schedule, or alternative ODE-solver comparison.
- No complete overlap/window matrix.
- No five-seed posterior uncertainty map for every baseline.
- No multi-source independent cohort or paired real data with calibrated PSFs.
- No 512x512 or megapixel scalability result.

No unavailable result is represented as complete.
