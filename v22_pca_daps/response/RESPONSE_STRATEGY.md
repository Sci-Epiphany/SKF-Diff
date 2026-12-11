# V22 reviewer-response strategy

## General position

The response must acknowledge that R1 exceeded the scope of an incremental
revision. The submitted V22 therefore restores DB-DAPS as the main framework.
The PCA field predictor replaces only the full-field kernel denoiser in the
PSF branch; the image branch, outer annealing, EFF likelihood, and coupled
correction remain active. Final estimates still come from joint inference.

No DB-DAPS result is silently reused for PCA-DAPS. Every quantitative table
will identify the matched cohort, correction budget, seeds, and checkpoint.

## Reviewer 1

1. State explicitly that the core method is restored and no longer presented
   as a new fixed-operator method.
2. Add matched FKNet/PCA, orthogonal, local, fixed-field, EFF, grid, support,
   schedule, and seed ablations.
3. Re-run comparisons under one protocol. Retain the original LSUN study as a
   controlled subset or clearly separated baseline, not as a mixed protocol.
4. Report direct PSF metrics in the main paper and retain unfavorable
   centroid/operator results.

## Reviewer 3

1. Agree that the R1 redesign was not an incremental change.
2. Explain the new role precisely: PCA supplies a probabilistic clean-field
   center inside the existing sampler; it does not fix the final operator.
3. Include unrestricted, orthogonal, and orthogonal-local residual controls so
   the PCA and residual roles are separately testable.
4. Report predicted-center, fixed-center, and joint-sampling variants to show
   whether annealing and EFF remain useful.
5. Add model-mismatch, PSF perturbation, support, inference-seed, and
   independent-cohort studies. Keep claims at normalized intensity kernels
   because calibrated real PSFs are not available.

## Reviewer 6

1. Supply systematic PCA-only, residual-only, orthogonal, local, spectral,
   operator-loss, and moment-weight ablations.
2. Report sensitivity for PCA rank, grid, support, overlap, EFF versus
   blockwise operator, correction steps, and outer levels.
3. Add discontinuity and support-truncation tests.
4. Use a clearer method figure, feature dimensions, and notation table.

## Prohibited wording

- Do not call PCA, diffusion, EFF, CG, or bilinear interpolation a new
  mechanism on its own.
- Do not claim overall superiority over same-domain Concertormer.
- Do not describe an uncalibrated intensity kernel as a calibrated physical
  PSF.
- Do not state that all 52 comments are fully resolved when an ablation is
  still marked pending.
