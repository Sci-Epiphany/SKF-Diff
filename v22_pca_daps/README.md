# V22 PCA-DAPS revision workspace

Created 2026-12-11 for the Neurocomputing R2 revision.

## Scope

- Preserve DB-DAPS dual-branch decoupled annealing, EFF, and joint correction.
- Replace the FKNet full-field kernel denoiser with a root-PCA/residual field
  center in the PSF branch.
- Evaluate unrestricted, orthogonal, and orthogonal-local residuals.
- Add a robust centroid/covariance moment regularizer.
- Report direct kernel, centroid, operator, image, runtime, and memory metrics.

## Main directories

- `code/`: models, DB-DAPS/PCA-DAPS runner, field-proxy training and analysis.
- `protocol/`: frozen experiment matrix and acceptance gates.
- `experiments/`: immutable experiment output directories.
- `metrics/`: matched summaries and paired analyses.
- `manuscript/`: V22 LaTeX source, figures, compiled PDF, and build resources.
- `response/`: reviewer-response drafts and final response.
- `checkpoints/`: reserved for selected checkpoints.

## Reproducibility

Synthetic field work uses
`diagnostics_v88/local_inverse_risk_preparation_v1/LOCAL_TRAIN_CAL_MANIFEST.json`.
DB-DAPS sampling uses `/media/gsn/DATA/neurocom_local/models` and the frozen
pickle cases under `/media/gsn/DATA/neurocom_local/data`.

The root v86 checkpoint is
`diagnostics_v86/selected_asset_v1/ema_step_016000.pt`. The strongest existing
original-route checkpoint remains
`resume_accuracy_20261106/formal_terminal_correction_v1/best.pt`.

