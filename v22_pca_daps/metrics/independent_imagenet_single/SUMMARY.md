# Independent ImageNet single-case diagnostic

This is one frozen ImageNet-derived case, not an independent cohort. Both
methods use five outer levels, 20 inner corrections, seed 0, the same image
prior, and the same observation.

| Method | Image PSNR | Image SSIM | Reblur PSNR | Reblur SSIM | PSF L1 | Centroid |
|---|---:|---:|---:|---:|---:|---:|
| DB-DAPS | 10.92645 | 0.30629 | 14.85943 | 0.31196 | 1.43696 | 0.29583 |
| PCA-DAPS | 10.92669 | 0.30639 | 21.89739 | 0.43108 | 1.17804 | 0.63864 |

PCA-DAPS improves reblurring and direct kernel error on this case, while its
centroid error is worse. The result is retained as a software and
source-domain sanity check only; it cannot establish independent-cohort
generalization.
