Evaluated on 2067 closed issues whose resolving PR touched >=1 graph file.

| k | file-hit@k | random | dir-hit@k | random |
|---|---|---|---|---|
| 1 | 0.299 | 0.009 | 0.471 | 0.107 |
| 3 | 0.459 | 0.026 | 0.671 | 0.255 |
| 5 | 0.524 | 0.043 | 0.749 | 0.362 |

Per repo (k=3):

| repo                   |   file_hit@3 |   rand_file_hit@3 |   dir_hit@3 |   n |
|:-----------------------|-------------:|------------------:|------------:|----:|
| expressjs/express      |        0.542 |             0.464 |       0.833 |  24 |
| helm/helm              |        0.369 |             0.024 |       0.469 | 160 |
| huggingface/accelerate |        0.432 |             0.055 |       0.748 | 222 |
| huggingface/datasets   |        0.562 |             0.039 |       0.776 | 192 |
| matplotlib/matplotlib  |        0.467 |             0.009 |       0.714 | 276 |
| networkx/networkx      |        0.587 |             0.013 |       0.741 | 402 |
| pandas-dev/pandas      |        0.395 |             0.013 |       0.557 | 334 |
| sqlalchemy/sqlalchemy  |        0.43  |             0.023 |       0.781 | 151 |
| vuejs/core             |        0.359 |             0.014 |       0.578 | 306 |