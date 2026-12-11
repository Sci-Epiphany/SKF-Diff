# PCA-DAPS grid and boundary-mismatch study

Cases: 100. Lower is better for errors and operator residuals.

| Evaluation | Kernel L1 | Relative operator error |
|---|---:|---:|
| Matched 8x8 | 0.607865 | 0.085156 |
| 4x4 operator on 8x8 observation | - | 16.842239 |
| 16x16 operator on 8x8 observation | - | 10.943739 |
| 8x8 predictor on 4x4 observation | 1.346685 | 0.031647 |
| 8x8 predictor on 16x16 observation | 1.193597 | 0.157847 |
| Discontinuous reference | 0.736875 | 0.121587 |

## Discontinuity boundary diagnostics

- Truth boundary moment jump: 7.053965
- Predicted boundary moment jump: 0.190875
- Truth moment regularizer: 4.333067
- Predicted moment regularizer: 0.351381

## Paired intervals

- operator_g4_on_g8: 16.757083, 95% [12.142162, 21.993167]
- operator_g16_on_g8: 10.858583, 95% [7.695836, 14.530939]
- cross_g8model_on_g4_kernel_l1: 1.261529, 95% [1.221760, 1.301187]
- cross_g8model_on_g4_operator: -0.053509, 95% [-0.070190, -0.038138]
- cross_g8model_on_g16_kernel_l1: 1.108441, 95% [1.042579, 1.172963]
- cross_g8model_on_g16_operator: 0.072691, 95% [0.054501, 0.090947]
- discontinuous_kernel_l1: 0.651719, 95% [0.571276, 0.733894]
- discontinuous_operator: 0.036430, 95% [0.022160, 0.051641]
- discontinuous_pred_boundary_jump: -6.863090, 95% [-8.370196, -5.480765]
- discontinuous_pred_regularizer: -3.981686, 95% [-4.920834, -3.077378]
