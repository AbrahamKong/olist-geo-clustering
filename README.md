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
| 4 | Dense N×N similarity matrix (double Python loop) on ~1M rows | 10¹² entries, ~8 TB: the likely reason it was abandoned | Deduplicate, then sample 20k points; sparse kNN graphs (≈ N·k edges) |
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

> **Status:** the numbers below are from `--synthetic` data (points scattered around the 27 state
> capitals, with injected outliers and duplicates), because the Kaggle file needs a login to download.
> They prove the pipeline end to end; put the real CSV in `data/` and rerun to get real results.

| method               |   clusters |   noise_share |   silhouette |   davies_bouldin |   modularity |   ARI_vs_region |   ARI_vs_state |   seconds |
|:---------------------|-----------:|--------------:|-------------:|-----------------:|-------------:|----------------:|---------------:|----------:|
| K-Means              |          5 |         0     |        0.479 |            0.743 |        0.544 |           0.893 |          0.369 |       0.1 |
| GMM                  |          5 |         0     |        0.493 |            0.75  |        0.467 |           0.81  |          0.343 |       0.1 |
| Spectral (kNN graph) |          5 |         0     |        0.387 |            0.851 |        0.643 |           0.602 |          0.349 |      18.5 |
| HDBSCAN (no K)       |          5 |         0.377 |        0.546 |            0.429 |      nan     |           0.309 |          0.381 |       1.5 |
| GNN (DMoN)           |          5 |         0     |        0.206 |            1.117 |        0.786 |           0.298 |          0.377 |      13.8 |

![clusters](results/synthetic/clusters.png)

### What the comparison shows

- **The GNN wins its own objective and loses on geometry.** DMoN reaches modularity 0.786 on the
  kNN graph, far above K-Means (0.544) and spectral (0.643), so the model trains correctly. But
  modularity rewards cutting the graph where few edges cross, not compact or region-shaped
  clusters, so its silhouette (0.21) and ARI vs regions (0.30) are the lowest.
- **On 2-D coordinates, simple wins.** K-Means and GMM are 100× faster and match the macro-regions
  best. (On synthetic data that is partly by construction: the points were generated around capitals.)
- **HDBSCAN finds the dense metro areas** (best silhouette and Davies-Bouldin) but labels 38% of
  points as noise, so it answers a different question: "where are the hubs?", not "split the country".
- **Choosing K needs evidence, not eyeballing.** Silhouette prefers K = 2 and BIC keeps improving
  up to 12; neither supports the original K = 4. Pick K from the business question (5 regions
  for logistics, 27 for states) and report the metrics.

### When a GNN is the right tool here

A GNN earns its cost when edges carry information that coordinates don't. For Olist that means
the other tables: a customer–seller graph from orders, with node features such as product
categories, review scores and freight cost. Clustering *that* graph finds trading communities
that a map can't show. That is the natural next step for this repo.
