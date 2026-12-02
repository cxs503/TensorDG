# Shu--Osher certified reference vs DG ladder (3200 cells, Richardson + GCI)

## Reference certification (independent FV-WENO5/HLLC/SSP-RK3 ladder)

| levels | rel L1 difference |
|---|---|
| N=800 vs N=1600 | 0.230839 % |
| N=1600 vs N=3200 | 0.094893 % |
| N=3200 vs N=6400 | 0.041976 % |

| levels | observed order p |
|---|---|
| [800, 1600, 3200] | 1.2825 |
| [1600, 3200, 6400] | 1.1767 |

Reference = Richardson extrapolation of the finest level (p = 1.1767, Fs = 1.25).
Reference uncertainty (GCI of the finest level) = **0.041622 %** rel L1; extrapolation displacement of the raw finest level = 0.091531 %.

## DG legs vs certified reference (gate: < 5 % rel L1)

| configuration | rel L1 % | rel L2 % | whole | plateau | entropy zone | pre-shock sine | pass | margin to gate |
|---|---|---|---|---|---|---|---|---|
| DG P1 N=200 CFL=0.4 | 2.448436 | 5.247791 | 2.448436 | 0.000026 | 3.628456 | 0.000446 | PASS | 51.0 % of the 5 % budget |
| DG P1 N=400 CFL=0.4 | 1.545491 | 3.640531 | 1.545491 | 0.000000 | 2.290371 | 0.000046 | PASS | 69.1 % of the 5 % budget |
| DG P1 N=800 CFL=0.4 | 0.580254 | 1.490477 | 0.580254 | 0.000000 | 0.859915 | 0.000046 | PASS | 88.4 % of the 5 % budget |
| DG P2 N=200 CFL=0.4 | 2.413098 | 5.218572 | 2.413098 | 0.000003 | 3.576089 | 0.000489 | PASS | 51.7 % of the 5 % budget |
| DG P2 N=400 CFL=0.4 | 1.513771 | 3.592580 | 1.513771 | 0.000000 | 2.243363 | 0.000046 | PASS | 69.7 % of the 5 % budget |
| DG P2 N=800 CFL=0.4 | 0.564234 | 1.450073 | 0.564234 | 0.000000 | 0.836174 | 0.000046 | PASS | 88.7 % of the 5 % budget |
| DG P3 N=200 CFL=0.4 | 2.419341 | 5.237438 | 2.419341 | 0.001510 | 3.584788 | 0.000480 | PASS | 51.6 % of the 5 % budget |
| DG P3 N=400 CFL=0.4 | 1.520547 | 3.588690 | 1.520547 | 0.023957 | 2.244594 | 0.000060 | PASS | 69.6 % of the 5 % budget |
| DG P3 N=800 CFL=0.4 | 0.664745 | 1.458274 | 0.664745 | 0.381884 | 0.844666 | 0.000334 | PASS | 86.7 % of the 5 % budget |
| DG P2 N=400 CFL=0.1 | 1.517166 | 3.597468 | 1.517166 | 0.000000 | 2.248393 | 0.000046 | PASS | 69.7 % of the 5 % budget |
| DG P2 N=400 CFL=0.2 | 1.515633 | 3.594533 | 1.515633 | 0.000000 | 2.246122 | 0.000046 | PASS | 69.7 % of the 5 % budget |

