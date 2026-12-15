# Results on `olist_geolocation_dataset.csv`

Rows: 1,000,163 raw → 42 outside Brazil removed → 718,430 unique coordinates → 20,000 sampled.

Best K by silhouette: **2**; by GMM BIC: **12**. Methods compared at K = 5.

| method               |   clusters |   noise_share |   silhouette |   davies_bouldin |   modularity |   ARI_vs_region |   ARI_vs_state |   seconds |
|:---------------------|-----------:|--------------:|-------------:|-----------------:|-------------:|----------------:|---------------:|----------:|
| K-Means              |          5 |         0     |        0.469 |            0.855 |        0.665 |           0.652 |          0.588 |       0.1 |
| GMM                  |          5 |         0     |        0.205 |            1.195 |        0.724 |           0.32  |          0.262 |       0.5 |
| Spectral (kNN graph) |          5 |         0     |        0.316 |            0.97  |        0.745 |           0.343 |          0.422 |      11.4 |
| HDBSCAN (no K)       |         12 |         0.468 |        0.803 |            0.214 |      nan     |           0.07  |          0.237 |       1.6 |
| GNN (DMoN)           |          5 |         0     |        0.337 |            0.893 |        0.791 |           0.332 |          0.436 |      31.8 |

![model selection](model_selection.png)

![clusters](clusters.png)
