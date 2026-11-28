| Method | Usable on open issues? | P@10 [95% CI] (lift) | P@20 [95% CI] (lift) | P@50 [95% CI] (lift) |
|---|---|---|---|---|
| OpenMentor DEPLOYED: content features -> P(newcomer resolves) (LORO) | Yes | 0.300 [0.222, 0.400] (1.80x) | 0.322 [0.233, 0.361] (1.93x) | 0.284 [0.234, 0.324] (1.70x) |
| OpenMentor content features -> slow-to-close proxy, easy first (LORO) | Yes | 0.211 [0.133, 0.300] (1.26x) | 0.200 [0.142, 0.261] (1.20x) | 0.164 [0.133, 0.200] (0.99x) |
| NEGATIVE RESULT: predicted-file centrality + text + label (LORO) | Yes | 0.144 [0.078, 0.222] (0.87x) | 0.144 [0.100, 0.206] (0.87x) | 0.162 [0.136, 0.198] (0.97x) |
| OpenMentor creation-time model: text + label only (LORO) | Yes | 0.267 [0.161, 0.333] (1.60x) | 0.217 [0.150, 0.272] (1.30x) | 0.151 [0.121, 0.187] (0.91x) |
| Ablation: low PREDICTED centrality first | Yes | 0.133 [0.089, 0.222] (0.80x) | 0.128 [0.100, 0.208] (0.77x) | 0.147 [0.129, 0.188] (0.88x) |
| OpenMentor difficulty model, all 5 features (5-fold OOF) | No (uses resolving-PR info) | 0.233 [0.156, 0.311] (1.40x) | 0.217 [0.156, 0.270] (1.30x) | 0.213 [0.177, 0.251] (1.28x) |
| OpenMentor difficulty model, all 5 features (LORO) | No (uses resolving-PR info) | 0.233 [0.156, 0.322] (1.40x) | 0.206 [0.150, 0.261] (1.23x) | 0.209 [0.171, 0.244] (1.25x) |
| OpenMentor direct newcomer model, all 5 features (LORO) | No (uses resolving-PR info) | 0.256 [0.178, 0.361] (1.53x) | 0.250 [0.183, 0.311] (1.50x) | 0.227 [0.189, 0.264] (1.36x) |
| Ablation: low-centrality-first | No (uses resolving-PR info) | 0.167 [0.033, 0.133] (1.00x) | 0.100 [0.044, 0.122] (0.60x) | 0.096 [0.064, 0.118] (0.57x) |
| Ablation: short-text-first | Yes | 0.278 [0.178, 0.356] (1.66x) | 0.222 [0.156, 0.278] (1.33x) | 0.151 [0.121, 0.186] (0.91x) |
| Ablation: few-files-first | No (uses resolving-PR info) | 0.300 [0.167, 0.333] (1.80x) | 0.250 [0.183, 0.306] (1.50x) | 0.278 [0.204, 0.276] (1.66x) |
| Baseline: GFI/first-contribution label | Yes | 0.211 [0.111, 0.267] (1.26x) | 0.178 [0.122, 0.233] (1.07x) | 0.182 [0.153, 0.227] (1.09x) |
| Baseline: oldest-first | Yes | 0.144 [0.100, 0.244] (0.87x) | 0.128 [0.117, 0.222] (0.77x) | 0.158 [0.133, 0.199] (0.95x) |
| Baseline: newest-first | Yes | 0.322 [0.233, 0.422] (1.93x) | 0.250 [0.189, 0.308] (1.50x) | 0.173 [0.143, 0.213] (1.04x) |
| Baseline: random | Yes | 0.167 [0.158, 0.176] (1.00x) | 0.167 [0.158, 0.176] (1.00x) | 0.167 [0.158, 0.175] (1.00x) |

Macro-average base rate (what random ranking yields in expectation): 0.167