# RK-DG (CKS1998) reproduction comparison -- summary

Anchor: REPRO-DG-CKS1998  |  Reference: Cockburn & Shu, JCP 141 (1998) 199-224, Part V (RKDG)

## G1 -- convergence order (smooth advection, P1, SSP-RK3)

| ncells | h | L2 error |
|---|---|---|
| 20 | 0.05000 | 4.599705e-03 |
| 40 | 0.02500 | 1.085206e-03 |
| 80 | 0.01250 | 2.669430e-04 |
| 160 | 0.00625 | 6.645652e-05 |

Observed order: **2.0362**  (theory 2, gate >= 2.0)  ->  **PASS**

## G2 -- conservation (relative cell-average mass drift)

| case | ncells | mass0 | mass_final | rel_drift |
|---|---|---|---|---|
| G2_smooth_shifted | 20 | 1.000000 | 1.000000e+00 | 3.209e-14 |
| G2_smooth_shifted | 40 | 1.000000 | 1.000000e+00 | 6.439e-14 |
| G2_smooth_shifted | 80 | 1.000000 | 1.000000e+00 | 1.282e-13 |
| G2_smooth_shifted | 160 | 1.000000 | 1.000000e+00 | 2.568e-13 |
| G2_square_limited | 40 | 0.500000 | 5.000000e-01 | 3.531e-14 |
| G2_square_limited | 80 | 0.500000 | 5.000000e-01 | 6.750e-14 |
| G2_square_limited | 160 | 0.500000 | 5.000000e-01 | 1.243e-13 |
| G2_square_limited | 320 | 0.500000 | 5.000000e-01 | 2.380e-13 |

Worst relative drift: **2.568e-13**  (gate < 0.01)  ->  **PASS**

Environment: 3.11.6 / torch 2.7.1 / loongarch64
