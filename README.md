# Clustering Brazilian e-commerce locations: K-Means → GMM → Spectral → HDBSCAN → GNN

A rewrite of my CMPE 257 assignment
[Clustering_with_GNN_Assignment](https://github.com/AbrahamKong/CMPE257-Clustering_with_GNN_Assignment).
It clusters the ~1M customer/seller coordinates in the
[Olist geolocation dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce?select=olist_geolocation_dataset.csv)
and compares five methods, including an actual graph neural network.

## What was wrong in the original, and what changed

| # | Original notebook | Why it matters | This repo |
|---|---|---|---|
| 1 | Titled "Clustering with GNN" but contains **no GNN**: only K-Means and GMM run | The core of the assignment is missing | `src/gnn.py`: DMoN (Deep Modularity Networks), a GCN trained to maximise graph modularity on a kNN graph of the points |
| 2 | Spectral clustering is written but **entirely commented out** | Third method never ran | `SpectralClustering` on a sparse kNN affinity graph, runs in seconds |
| 3 | That spectral code had bugs: `metrix=` instead of `metric=`, `k` undefined in `transformToSpectral`, loop from 1 drops an eigenvector (K-1 dims), removed NumPy APIs `np.float` / `np.asscalar` | Would crash or give wrong embeddings | Replaced with the library implementation |
| 4 | Dense N×N similarity matrix (double Python loop) on 1,000,163 rows | 10¹² entries, ~8 TB: the likely reason it was abandoned | Deduplicate, then sample 20k points; sparse kNN graphs (≈ N·k edges) |
| 5 | No cleaning: the raw file has points in Europe, Asia and the ocean, plus heavy duplicate coordinates | Outliers drag K-Means centroids; duplicates over-weight big cities | Brazil bounding-box filter and coordinate de-duplication, with counts reported |
| 6 | Plots latitude on the x-axis | Brazil appears rotated 90° | Longitude on x, latitude on y, equal aspect |
| 7 | Euclidean distance on raw degrees | One degree of longitude is shorter than one of latitude away from the equator | Equirectangular projection to kilometres |
| 8 | Elbow tested only K = 2–6, chosen by eye; `metrics` imported but never used | K = 4 is a guess with no evidence | K = 2–12 with elbow, silhouette and GMM BIC (`results/*/model_selection.png`) |
| 9 | No `random_state` | Results change every run | Fixed seed everywhere |
| 10 | No evaluation at all: methods are only eyeballed | Can't say which method is better | Silhouette, Davies-Bouldin, and Adjusted Rand Index against Brazil's 5 IBGE macro-regions and 27 states |
| 11 | Hard-coded Colab path `/content/...`, duplicate imports, empty README | Not reproducible outside that Colab session | CLI script, `requirements.txt`, `--synthetic` mode that runs with no download |

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# Download olist_geolocation_dataset.csv from Kaggle into data/ (not committed: Kaggle licence), then:
.venv/bin/python src/run.py                     # results/ : summary.md, metrics.csv, clusters.png
.venv/bin/python src/run.py --synthetic --out results/synthetic   # no download: pipeline check
```

Options: `--k 5` (clusters to compare at; 5 = macro-regions), `--sample 20000`, `--seed 0`.

## Methods

- **K-Means / GMM**: centroid and Gaussian baselines. GMM uses full covariances, so it can follow
  the elongated São Paulo–Rio corridor.
- **Spectral**: eigenvectors of the kNN-graph Laplacian, then cluster-QR assignment.
- **HDBSCAN**: density-based, picks the number of clusters itself and marks sparse points as noise.
- **GNN (DMoN)**: points are nodes, edges join 10 nearest neighbours. Two GCN layers and a softmax
  head give soft assignments; the loss is −modularity + a collapse regulariser
  ([Tsitsulin et al., JMLR 2023](https://jmlr.org/papers/v24/20-998.html)). Plain PyTorch.

## Results

Real data: `olist_geolocation_dataset.csv` (Kaggle, 61 MB, SHA-256 `b514f6fc…6d88d6`).
1,000,163 rows → 42 outside Brazil removed → 718,430 unique coordinates (28% of rows were
duplicates) → 20,000 sampled (seed 0). Best K by silhouette: 2; by GMM BIC: 12. Methods compared at K = 5.

| method               |   clusters |   noise_share |   silhouette |   davies_bouldin |   modularity |   ARI_vs_region |   ARI_vs_state |   seconds |
|:---------------------|-----------:|--------------:|-------------:|-----------------:|-------------:|----------------:|---------------:|----------:|
| K-Means              |          5 |         0     |        0.469 |            0.855 |        0.665 |           0.652 |          0.588 |       0.1 |
| GMM                  |          5 |         0     |        0.205 |            1.195 |        0.724 |           0.32  |          0.262 |       0.5 |
| Spectral (kNN graph) |          5 |         0     |        0.316 |            0.97  |        0.745 |           0.343 |          0.422 |      11.4 |
| HDBSCAN (no K)       |         12 |         0.468 |        0.803 |            0.214 |      nan     |           0.07  |          0.237 |       1.6 |
| GNN (DMoN)           |          5 |         0     |        0.337 |            0.893 |        0.791 |           0.332 |          0.436 |      31.8 |

![clusters](results/clusters.png)

![model selection](results/model_selection.png)

### What the comparison shows

- **K-Means matches Brazil's regions best** (ARI 0.65 vs the 5 macro-regions, 0.59 vs states) and
  runs in 0.1 s. On 2-D coordinates, the simplest method is the strongest baseline.
- **The GNN wins its own objective.** DMoN has the highest modularity (0.79) on the shared kNN
  graph, so it trains correctly. But modularity rewards cutting where few edges cross, not
  region-shaped clusters, so it is mid-pack on silhouette (0.34) and ARI (0.33).
- **The GNN behaves like a learned spectral cut.** Spectral clustering on the same graph lands close
  to it (modularity 0.75, ARI 0.34) in a third of the time.
- **GMM spends one component on the São Paulo metro.** Full covariances let it fit a tiny, very
  dense Gaussian there, which drags its silhouette down to 0.21.
- **HDBSCAN answers a different question.** It finds 12 metro hubs (silhouette 0.80) but marks 47%
  of points as noise: "where are the hubs?", not "split the country".
- **K = 4 from the original had no support.** Silhouette prefers 2 and BIC keeps improving up to 12.
  Choose K from the use case (5 regions for logistics, 27 for states) and report the metrics.
- **Graph connectivity matters.** With 10 neighbours the real kNN graph falls into 9 pieces; spectral
  then spent its clusters on tiny islands (modularity 0.02, 346 s). 30 neighbours gives one
  connected graph (`GRAPH_K` in `src/run.py`).

### When a GNN is the right tool here

A GNN earns its cost when edges carry information that coordinates don't. For Olist that means
the other tables: a customer–seller graph from orders, with node features such as product
categories, review scores and freight cost. Clustering *that* graph finds trading communities
that a map can't show. That is the natural next step for this repo.

### Pipeline check on synthetic data

`--synthetic` generates points around the 27 state capitals with injected outliers and duplicates,
so the code can be tested without the download. Its numbers are not results (K-Means matches the
regions by construction).

| method               |   clusters |   noise_share |   silhouette |   davies_bouldin |   modularity |   ARI_vs_region |   ARI_vs_state |   seconds |
|:---------------------|-----------:|--------------:|-------------:|-----------------:|-------------:|----------------:|---------------:|----------:|
| K-Means              |          5 |         0     |        0.479 |            0.743 |        0.546 |           0.893 |          0.369 |       0.1 |
| GMM                  |          5 |         0     |        0.493 |            0.75  |        0.471 |           0.81  |          0.343 |       0.1 |
| Spectral (kNN graph) |          5 |         0     |        0.351 |            0.745 |        0.574 |           0.396 |          0.164 |      17.4 |
| HDBSCAN (no K)       |          5 |         0.377 |        0.546 |            0.429 |      nan     |           0.309 |          0.381 |       1.5 |
| GNN (DMoN)           |          5 |         0     |        0.173 |            1.161 |        0.778 |           0.241 |          0.345 |      29.1 |

## Dataset check

All nine Olist tables are in `data/` locally (not committed). Checked on 2026-12-14:

| Table | Rows | Notes |
|---|---|---|
| geolocation | 1,000,163 | 42 points outside Brazil, 28% duplicate coordinates |
| customers | 99,441 | 96,096 unique people (`customer_unique_id`) |
| orders | 99,441 | 2016-09 → 2018-10; 97% delivered; nulls are undelivered dates |
| order_items | 112,650 | every row joins to an order, product and seller |
| order_payments | 103,886 | |
| order_reviews | 100,000 | 827 review ids cover more than one order (Kaggle quirk, not corruption): join on `order_id` |
| products | 32,951 | |
| sellers | 3,095 | 23 states; 60% in São Paulo |
| category translation | 71 | |

## Next steps

The obvious graph, customers ↔ sellers, is a poor fit as-is: **97% of customers bought from only one
seller**, so most customer nodes are leaves with a single edge and a GNN has little structure to
learn from. These steps work around that:

1. **Seller similarity graph.** Make sellers the nodes (3,095) and link two sellers when they sell
   in the same product categories to customers in the same zip-prefix areas. Node features: category
   mix, mean price and freight, review score, delivery delay, seller state.
2. **Cluster it with DMoN and compare with geography.** Reuse `src/gnn.py`. Measure how far the trading
   communities differ from the geographic clusters (ARI vs seller state, vs the K-Means regions here),
   since only 36% of purchases are within the buyer's own state.
3. **Baselines first.** K-Means on the same seller features without the graph, and spectral clustering
   on the same graph. The GNN only earns its place if it beats both.
4. **State-to-state flow graph.** A 27-node weighted graph of who buys from where (São Paulo sells
   to the whole country). Small enough to visualise, and a sanity check for the seller communities.
5. **Use the clusters for something.** Join them to delivery delay and review score: do some seller
   communities ship late and get worse reviews? That turns clustering into an actionable finding.
6. **Stretch: link prediction.** Train a GNN to predict which category a region will buy next, which
   is where the graph structure gives information that coordinates can't.
