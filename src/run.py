"""Compare K-Means, GMM, spectral clustering, HDBSCAN and a GNN (DMoN) on Olist geolocations.

  python src/run.py                         # uses data/olist_geolocation_dataset.csv
  python src/run.py --synthetic             # no download needed; checks the pipeline end to end
  python src/run.py --k 5 --sample 20000    # 5 = Brazil's macro-regions
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering  # noqa: E402
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

import data  # noqa: E402
import gnn  # noqa: E402

# Neighbours per point in the shared graph. 10 leaves the real data in 9 pieces (spectral then
# spends clusters on tiny islands); 30 makes it one connected graph.
GRAPH_K = 30
DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "olist_geolocation_dataset.csv"


def silhouette(xy, labels, seed):
    keep = labels >= 0  # HDBSCAN noise is -1
    if len(set(labels[keep])) < 2:
        return np.nan
    return silhouette_score(xy[keep], labels[keep], sample_size=min(5000, keep.sum()), random_state=seed)


def modularity(adj, labels):
    """Graph modularity of a hard labelling on the shared kNN graph (the GNN's own objective)."""
    if (labels < 0).any():
        return np.nan
    _, inv = np.unique(labels, return_inverse=True)
    s = torch.nn.functional.one_hot(torch.tensor(inv).long()).float()
    return gnn.dmon_loss(s, adj)[1]


def model_selection(xy, ks, seed, out):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(xy)
        gm = GaussianMixture(n_components=k, n_init=2, random_state=seed).fit(xy)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette(xy, km.labels_, seed),
                     "gmm_bic": gm.bic(xy)})
    sel = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, col, title in zip(ax, ["inertia", "silhouette", "gmm_bic"],
                             ["K-Means elbow (inertia)", "K-Means silhouette (higher = better)",
                              "GMM BIC (lower = better)"]):
        a.plot(sel.k, sel[col], marker="o")
        a.set_title(title)
        a.set_xlabel("K")
    fig.tight_layout()
    fig.savefig(out / "model_selection.png", dpi=130)
    plt.close(fig)
    return sel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_CSV)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--sample", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()

    if not a.synthetic and not a.data.exists():
        raise SystemExit(f"{a.data} not found. Download it from Kaggle (see README) or pass --synthetic.")
    df, stats = data.load(None if a.synthetic else a.data, a.sample, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    xy = df[["x_km", "y_km"]].to_numpy()
    print("data:", stats)

    sel = model_selection(xy, range(2, 13), a.seed, a.out)
    best_sil = int(sel.loc[sel.silhouette.idxmax(), "k"])
    best_bic = int(sel.loc[sel.gmm_bic.idxmin(), "k"])
    print(f"best K by silhouette: {best_sil}, by GMM BIC: {best_bic}; comparing methods at K={a.k}")

    methods = {
        "K-Means": lambda: KMeans(n_clusters=a.k, n_init=10, random_state=a.seed).fit_predict(xy),
        "GMM": lambda: GaussianMixture(n_components=a.k, n_init=3, random_state=a.seed).fit(xy).predict(xy),
        "Spectral (kNN graph)": lambda: SpectralClustering(
            n_clusters=a.k, affinity="nearest_neighbors", n_neighbors=GRAPH_K, assign_labels="cluster_qr",
            random_state=a.seed).fit_predict(xy),
        "HDBSCAN (no K)": lambda: HDBSCAN(min_cluster_size=max(50, len(xy) // 100)).fit_predict(xy),
        "GNN (DMoN)": lambda: gnn.fit_predict(xy, a.k, k=GRAPH_K, seed=a.seed),
    }
    adj = gnn.knn_adjacency(xy, GRAPH_K)
    rows, labels = [], {}
    for name, fn in methods.items():
        t = time.time()
        lab = np.asarray(fn())
        secs = time.time() - t
        labels[name] = lab
        keep = lab >= 0
        rows.append({
            "method": name, "clusters": len(set(lab[keep])), "noise_share": round(1 - keep.mean(), 3),
            "silhouette": round(silhouette(xy, lab, a.seed), 3),
            "davies_bouldin": round(davies_bouldin_score(xy[keep], lab[keep]), 3) if len(set(lab[keep])) > 1 else np.nan,
            "modularity": round(modularity(adj, lab), 3),
            "ARI_vs_region": round(adjusted_rand_score(df.region, lab), 3),
            "ARI_vs_state": round(adjusted_rand_score(df.geolocation_state, lab), 3),
            "seconds": round(secs, 1),
        })
        print(rows[-1])
    res = pd.DataFrame(rows)
    res.to_csv(a.out / "metrics.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9.5))
    panels = [("IBGE macro-region (reference)", pd.factorize(df.region)[0])] + list(labels.items())
    for ax, (name, lab) in zip(axes.flat, panels):
        noise = lab < 0
        ax.scatter(df.geolocation_lng[noise], df.geolocation_lat[noise], s=1, c="lightgrey")
        ax.scatter(df.geolocation_lng[~noise], df.geolocation_lat[~noise], s=1, c=lab[~noise], cmap="tab10")
        ax.set_title(name)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(a.out / "clusters.png", dpi=130)
    plt.close(fig)

    src = "synthetic data (pipeline check only)" if a.synthetic else f"`{a.data.name}`"
    md = [f"# Results on {src}", "",
          f"Rows: {stats['rows_raw']:,} raw → {stats['rows_outside_brazil']:,} outside Brazil removed → "
          f"{stats['rows_unique']:,} unique coordinates → {stats['rows_used']:,} sampled.", "",
          f"Best K by silhouette: **{best_sil}**; by GMM BIC: **{best_bic}**. Methods compared at K = {a.k}.", "",
          res.to_markdown(index=False), "",
          "![model selection](model_selection.png)", "", "![clusters](clusters.png)", ""]
    (a.out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {a.out}/summary.md, metrics.csv, model_selection.png, clusters.png")


if __name__ == "__main__":
    main()
