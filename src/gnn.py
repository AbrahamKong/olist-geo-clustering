"""Graph neural network clustering with DMoN (Tsitsulin et al., 2023, "Graph Clustering with
Graph Neural Networks", JMLR). Plain PyTorch, no torch_geometric needed.

Points become nodes of a k-nearest-neighbour graph. A GCN encodes each node from its
neighbourhood, a softmax head gives soft cluster assignments S, and the loss maximises the
graph's modularity under S plus a collapse regulariser that keeps clusters from all merging.
"""

import numpy as np
import torch
from sklearn.neighbors import kneighbors_graph


def knn_adjacency(coords, k=10):
    a = kneighbors_graph(coords, k, mode="connectivity", include_self=False)
    a = ((a + a.T) > 0).astype(np.float32).tocoo()  # symmetric
    idx = torch.tensor(np.vstack([a.row, a.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.ones(a.nnz), a.shape).coalesce()


def gcn_norm(adj):
    """D^-1/2 (A + I) D^-1/2 as a sparse tensor."""
    n = adj.shape[0]
    eye = torch.sparse_coo_tensor(torch.arange(n).repeat(2, 1), torch.ones(n), (n, n))
    a = (adj + eye).coalesce()
    deg = torch.sparse.sum(a, 1).to_dense()
    r, c = a.indices()
    vals = a.values() / torch.sqrt(deg[r] * deg[c])
    return torch.sparse_coo_tensor(a.indices(), vals, a.shape).coalesce()


class DMoN(torch.nn.Module):
    def __init__(self, n_in, n_clusters, hidden=64, dropout=0.1):
        super().__init__()
        self.gcn1 = torch.nn.Linear(n_in, hidden)
        self.gcn2 = torch.nn.Linear(hidden, hidden)
        self.head = torch.nn.Linear(hidden, n_clusters)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x, a_norm):
        h = torch.selu(torch.sparse.mm(a_norm, self.gcn1(x)))
        h = torch.selu(torch.sparse.mm(a_norm, self.gcn2(h)))
        return torch.softmax(self.head(self.drop(h)), dim=1)


def dmon_loss(s, adj, collapse_weight=1.0):
    n, k = s.shape
    deg = torch.sparse.sum(adj, 1).to_dense().unsqueeze(1)           # n x 1
    two_m = deg.sum()
    a_s = torch.sparse.mm(adj, s)                                      # n x k
    modularity = (torch.trace(s.T @ a_s) - ((s.T @ deg) ** 2).sum() / two_m) / two_m
    collapse = torch.linalg.norm(s.sum(0)) / n * np.sqrt(k) - 1
    return -modularity + collapse_weight * collapse, modularity.item()


def fit_predict(coords, n_clusters, k=10, epochs=300, lr=1e-2, seed=0, log=None):
    torch.manual_seed(seed)
    adj = knn_adjacency(coords, k)
    a_norm = gcn_norm(adj)
    x = torch.tensor((coords - coords.mean(0)) / coords.std(0), dtype=torch.float32)
    model = DMoN(x.shape[1], n_clusters)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss, mod = dmon_loss(model(x, a_norm), adj)
        loss.backward()
        opt.step()
        if log is not None and (epoch % 50 == 0 or epoch == epochs - 1):
            log.append((epoch, loss.item(), mod))
    model.eval()
    with torch.no_grad():
        return model(x, a_norm).argmax(1).numpy()
