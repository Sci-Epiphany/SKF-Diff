# Matched sampler summary

| Variant | n | Image PSNR | Image SSIM | Reblur PSNR | Reblur SSIM | PSF L1 | Centroid | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dbdaps | 9 | 11.2514 | 0.3450 | 15.3159 | 0.3167 | 1.6315 | 1.9124 | 45.06 |
| pca_daps | 9 | 11.2521 | 0.3452 | 20.2326 | 0.4856 | 0.9656 | 1.8671 | 49.00 |
| pca_daps_moment | 9 | 11.2521 | 0.3452 | 20.2326 | 0.4856 | 0.9656 | 1.8671 | 47.51 |

## Paired variants minus DB-DAPS

### pca_daps

- image_psnr: 0.000714, 95% [0.000384, 0.001128]
- image_ssim: 0.000199, 95% [0.000111, 0.000297]
- reblur_psnr: 4.916679, 95% [4.291013, 5.573834]
- reblur_ssim: 0.168927, 95% [0.103051, 0.233923]
- inference_seconds: 3.943080, 95% [-5.338892, 14.074413]
- l1_per_kernel: -0.665930, 95% [-1.253038, -0.149053]
- rmse_coefficient: 0.002293, 95% [-0.005952, 0.009958]
- centroid_pixels: -0.045299, 95% [-0.314392, 0.202979]
- negative_fraction: 0.000000, 95% [0.000000, 0.000000]

### pca_daps_moment

- image_psnr: 0.000714, 95% [0.000384, 0.001128]
- image_ssim: 0.000199, 95% [0.000111, 0.000297]
- reblur_psnr: 4.916679, 95% [4.291013, 5.573834]
- reblur_ssim: 0.168927, 95% [0.103051, 0.233923]
- inference_seconds: 2.451985, 95% [-9.517805, 13.992814]
- l1_per_kernel: -0.665930, 95% [-1.253038, -0.149053]
- rmse_coefficient: 0.002293, 95% [-0.005952, 0.009958]
- centroid_pixels: -0.045299, 95% [-0.314392, 0.202979]
- negative_fraction: 0.000000, 95% [0.000000, 0.000000]

