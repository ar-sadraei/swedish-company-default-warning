# Stage 2d: conformal prediction (2026-12-18)

Plan: see the top of `src/conformal.py` (written before the results were seen).

A company is flagged when its stage 1 score is at least a threshold learned from the scores of bankrupt companies in an earlier year. The target is the share of bankrupt companies flagged.

## Check 1: validity inside 2022

Threshold from 2,343 randomly chosen 2022 bankrupt companies; coverage measured on the other 2,343. Workload measured on all 2022 companies that were not used.

| Target | Bankrupt flagged (95% interval) | Companies flagged | Flagged that went bankrupt |
|---|---|---|---|
| 50% | 50.0% (48.0 to 52.0) | 7.7% | 6.5% |
| 80% | 81.1% (79.5 to 82.7) | 25.4% | 3.2% |
| 90% | 91.5% (90.4 to 92.6) | 41.1% | 2.2% |
| 95% | 95.8% (95.0 to 96.6) | 53.9% | 1.8% |

## Check 2: calibrated on 2022, tested on 2023

Threshold from all 4,686 bankrupt companies filed in 2022. Tested on 8,615 bankrupt companies filed in 2023 (300,480 companies).

| Target | Bankrupt flagged (95% interval) | Companies flagged | Flagged that went bankrupt |
|---|---|---|---|
| 50% | 45.5% (44.4 to 46.5) | 8.1% | 16.0% |
| 80% | 76.6% (75.7 to 77.5) | 25.6% | 8.6% |
| 90% | 88.5% (87.9 to 89.2) | 39.9% | 6.4% |
| 95% | 94.2% (93.7 to 94.7) | 52.4% | 5.2% |

## Check 3: who is covered (target 90%, calibrated on 2022, tested on 2023)

| Group | Companies | Bankrupt | Bankrupt flagged (95% interval) | Companies flagged |
|---|---|---|---|---|
| size: smallest third | 95,830 | 3,587 | 89.9% (88.9 to 90.8) | 58.5% |
| size: middle third | 94,871 | 2,671 | 89.2% (88.0 to 90.4) | 35.5% |
| size: largest third | 108,490 | 2,195 | 84.8% (83.3 to 86.3) | 26.5% |
| age: under 3 years | 71,422 | 2,730 | 92.6% (91.6 to 93.6) | 55.8% |
| age: 3 to 10 years | 128,877 | 4,046 | 89.1% (88.1 to 90.0) | 39.4% |
| age: over 10 years | 100,181 | 1,839 | 81.4% (79.6 to 83.2) | 29.0% |
