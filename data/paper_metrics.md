# Paper metrics (Tables III and IV)

Base rate (macro): 0.167. Random: AUC 0.500, P@k = base rate.

## Table III: macro-average over nine repositories

| method                                 |   P@5 |   P@10 |   P@20 |   Hit@5 |   AUC |   AUC_lo |   AUC_hi |
|:---------------------------------------|------:|-------:|-------:|--------:|------:|---------:|---------:|
| Deployed model (LORO)                  | 0.378 |  0.3   |  0.322 |   0.889 | 0.64  |    0.62  |    0.657 |
| Time-to-close proxy, 5 features (LORO) | 0.333 |  0.233 |  0.206 |   0.778 | 0.633 |    0.617 |    0.651 |
| Text length + label (LORO)             | 0.289 |  0.267 |  0.217 |   0.778 | 0.473 |    0.453 |    0.495 |
| GFI label                              | 0.089 |  0.122 |  0.128 |   0.333 | 0.515 |    0.493 |    0.54  |
| Newest first                           | 0.467 |  0.322 |  0.25  |   1     | 0.512 |    0.487 |    0.538 |
| Oldest first                           | 0.089 |  0.144 |  0.128 |   0.333 | 0.488 |    0.467 |    0.51  |

## Table IV: deployed model per repository

| repo       |   base_rate |   AUC |   P@10 |   newest_AUC |   newest_P@10 |
|:-----------|------------:|------:|-------:|-------------:|--------------:|
| sqlalchemy |       0.034 | 0.826 |    0.5 |        0.56  |           0.1 |
| helm       |       0.204 | 0.743 |    0.3 |        0.519 |           0.7 |
| networkx   |       0.138 | 0.718 |    0.4 |        0.472 |           0.3 |
| core       |       0.096 | 0.685 |    0.4 |        0.512 |           0.1 |
| pandas     |       0.095 | 0.616 |    0.2 |        0.511 |           0.5 |
| datasets   |       0.344 | 0.601 |    0.4 |        0.574 |           0.2 |
| matplotlib |       0.13  | 0.56  |    0.2 |        0.515 |           0.6 |
| express    |       0.264 | 0.513 |    0.3 |        0.506 |           0.3 |
| accelerate |       0.198 | 0.499 |    0   |        0.442 |           0.1 |
