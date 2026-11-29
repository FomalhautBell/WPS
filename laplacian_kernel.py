"""Regularised Laplacian kernel R = (I + alpha L_sym)^-1 on a symmetric kNN graph built from a feature kernel."""
import numpy as np


def knn_graph(K, k):
    """Symmetric weighted kNN graph from a similarity matrix (weights = max(similarity, 0))."""
    S = np.maximum(K, 0.0).copy()
    np.fill_diagonal(S, 0.0)
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    A = np.zeros_like(S)
    rows = np.arange(len(S))[:, None]
    A[rows, idx] = S[rows, idx]
    return np.maximum(A, A.T)


def regularised_laplacian(A, alpha):
    d = A.sum(1)
    inv = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    Lsym = np.eye(len(A)) - inv[:, None] * A * inv[None, :]
    R = np.linalg.inv(np.eye(len(A)) + alpha * Lsym)
    dd = np.sqrt(np.maximum(np.diag(R), 1e-12))
    return R / dd[:, None] / dd[None, :]                      # unit diagonal, comparable to the cosine kernels
