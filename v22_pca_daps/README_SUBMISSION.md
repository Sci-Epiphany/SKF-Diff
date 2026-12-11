# V22 submission package

Manuscript: NEUCOM-D-26-19575R1

Title: PCA-Guided Dual-Branch Decoupled Annealing Posterior Sampling for Blind
Spatially Variant Image Deblurring

## Files

- `01_Manuscript_PCA-DAPS_V22.pdf`: compiled manuscript.
- `02_Response_to_Reviewers_V22.docx`: editable point-by-point response.
- `03_Response_to_Reviewers_V22.pdf`: rendered response for inspection.
- `04_Supplement_V22.pdf`: V22-only supplement.
- `05_Cover_Letter_V22.docx`: editable cover letter.
- `06_Cover_Letter_V22.pdf`: rendered cover letter.
- `V22_Source_and_Evidence.zip`: source, summaries, response builders,
  manuscript source, supplement source and completion records.
- `SHA256SUMS.txt`: file hashes.

## Revision position

V22 restores DB-DAPS as the inference framework. The image branch, decoupled
annealing, EFF likelihood and coupled correction remain active. The full-field
FKNet denoiser is replaced by a root-PCA/residual field center.

The response reports matched field and sampler studies, a two-seed
4x4/8x8/16x16 grid-specific retraining study, a 100-case grid and boundary
mismatch study, support and centroid perturbations, three inference seeds, and
one clearly identified ImageNet-derived diagnostic. Unfavorable results are
retained: image-quality changes are small, centroid improvement is not
significant, final field refinement is weak at the inherited kernel step size,
and discontinuous fields are over-smoothed.

## Evidence boundaries

The submission does not claim a full factorial decoupling study, the complete
overlap/window matrix, five-seed uncertainty for every baseline, a
multi-source independent cohort, paired real data with calibrated PSFs, or
megapixel scalability. These boundaries are stated in the manuscript,
supplement and response.

## Build

Manuscript:

```bash
cd manuscript
TECTONIC_CACHE_DIR=/home/gsn/.cache/tectonic \
  /usr/lib/chatgpt/resources/tectonic/tectonic -X compile main.tex --keep-logs
```

Supplement:

```bash
cd supplement
TECTONIC_CACHE_DIR=/home/gsn/.cache/tectonic \
  /usr/lib/chatgpt/resources/tectonic/tectonic -X compile main.tex --keep-logs
```
