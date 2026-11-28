import numpy as np
from sklearn.datasets import load_wine, make_blobs, make_moons


def base_compacta(cluster_std=1.0, random_state=42):
    return make_blobs(n_samples=1000, centers=4, cluster_std=cluster_std, random_state=random_state)


def base_alongada():
    X, y = make_blobs(n_samples=900, centers=3, cluster_std=1.0, random_state=170)
    return X @ np.array([[0.6, -0.64], [-0.41, 0.85]]), y


def base_desbalanceada():
    X, y = make_blobs(n_samples=[600, 120, 80], centers=[[0, 0], [7, 0], [3.5, 5]],
                      cluster_std=[2.0, 0.5, 0.5], random_state=7)
    return X, y


def base_nao_convexa():
    return make_moons(n_samples=800, noise=0.06, random_state=42)


def base_wine():
    d = load_wine()
    return d.data, d.target


BASES = {
    "A. Compacta": (base_compacta, 4),
    "B. Alongada": (base_alongada, 3),
    "C. Desbalanceada": (base_desbalanceada, 3),
    "D. Não convexa": (base_nao_convexa, 2),
    "E. Wine (real)": (base_wine, 3),
}
