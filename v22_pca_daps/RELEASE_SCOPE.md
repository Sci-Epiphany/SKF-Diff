# V22 release scope

This directory contains the source, summaries and manuscript artifacts for the
V22 PCA-DAPS revision. It is separate from the earlier SKF-Diff fixed-operator
release at the repository root.

## Included

- DB-DAPS/PCA-DAPS model and sampler source.
- Matched sampler, field, moment, grid, mismatch, perturbation and seed
  summaries.
- Source for the grid-specific retraining, grid/interpolation mismatch,
  discontinuity, figure-generation and response-generation scripts.
- V22 manuscript and supplement source and compiled PDFs.
- Protocol and tests needed to inspect the reported computations.

## Not included

- Third-party pretrained image-diffusion weights.
- The selected field-predictor checkpoint when redistribution is not allowed.
- LSUN, Open Images or other source images.
- Full tensor checkpoints and per-case output tensors from every experiment.

The archived project retains the complete audit records. The public release is
intended to make the implementation and reported summaries inspectable, not to
provide a turnkey reproduction of restricted third-party assets.

## Claim boundaries

The V22 evidence is restricted to 256x256 synthetic evaluations and a single
cross-domain diagnostic source. The 8x8 grid is an evaluated compromise, not a
universal physical grid. Discontinuous fields are over-smoothed in the current
predictor. No calibrated real-optics PSF, megapixel scalability or real-time
claim is made.
