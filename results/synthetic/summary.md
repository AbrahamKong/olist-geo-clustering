# Results on synthetic data (pipeline check only)

Rows: 72,040 raw → 856 outside Brazil removed → 59,323 unique coordinates → 20,000 sampled.

Best K by silhouette: **2**; by GMM BIC: **12**. Methods compared at K = 5.

| method               |   clusters |   noise_share |   silhouette |   davies_bouldin |   modularity |   ARI_vs_region |   ARI_vs_state |   seconds |
|:---------------------|-----------:|--------------:|-------------:|-----------------:|-------------:|----------------:|---------------:|----------:|
| K-Means              |          5 |         0     |        0.479 |            0.743 |        0.544 |           0.893 |          0.369 |       0.1 |
| GMM                  |          5 |         0     |        0.493 |            0.75  |        0.467 |           0.81  |          0.343 |       0.1 |
| Spectral (kNN graph) |          5 |         0     |        0.387 |            0.851 |        0.643 |           0.602 |          0.349 |      18.5 |
| HDBSCAN (no K)       |          5 |         0.377 |        0.546 |            0.429 |      nan     |           0.309 |          0.381 |       1.5 |
| GNN (DMoN)           |          5 |         0     |        0.206 |            1.117 |        0.786 |           0.298 |          0.377 |      13.8 |

![model selection](model_selection.png)

![clusters](clusters.png)
