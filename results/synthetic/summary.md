# Results on synthetic data (pipeline check only)

Rows: 72,040 raw → 856 outside Brazil removed → 59,323 unique coordinates → 20,000 sampled.

Best K by silhouette: **2**; by GMM BIC: **12**. Methods compared at K = 5.

| method               |   clusters |   noise_share |   silhouette |   davies_bouldin |   modularity |   ARI_vs_region |   ARI_vs_state |   seconds |
|:---------------------|-----------:|--------------:|-------------:|-----------------:|-------------:|----------------:|---------------:|----------:|
| K-Means              |          5 |         0     |        0.479 |            0.743 |        0.546 |           0.893 |          0.369 |       0.1 |
| GMM                  |          5 |         0     |        0.493 |            0.75  |        0.471 |           0.81  |          0.343 |       0.1 |
| Spectral (kNN graph) |          5 |         0     |        0.351 |            0.745 |        0.574 |           0.396 |          0.164 |      17.4 |
| HDBSCAN (no K)       |          5 |         0.377 |        0.546 |            0.429 |      nan     |           0.309 |          0.381 |       1.5 |
| GNN (DMoN)           |          5 |         0     |        0.173 |            1.161 |        0.778 |           0.241 |          0.345 |      29.1 |

![model selection](model_selection.png)

![clusters](clusters.png)
