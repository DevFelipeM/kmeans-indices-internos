import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine, make_blobs, make_moons
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
FIG = BASE / "figuras-tema11"
RES = BASE / "resultados-tema11"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

SEEDS = range(30)
KS = range(2, 9)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300})


def base_compacta():
    return make_blobs(n_samples=1000, centers=4, cluster_std=1.0, random_state=42)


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

INDICES = {
    "silhueta": (silhouette_score, "max"),
    "davies_bouldin": (davies_bouldin_score, "min"),
    "calinski_harabasz": (calinski_harabasz_score, "max"),
}

dados = {}
rows, tempos = [], []
for nome, (fn, k_real) in BASES.items():
    X, y = fn()
    X = StandardScaler().fit_transform(X)
    dados[nome] = (X, y, k_real)
    for k in KS:
        for s in SEEDS:
            lab = KMeans(n_clusters=k, init="k-means++", n_init=1, random_state=s).fit_predict(X)
            r = {"base": nome, "k": k, "seed": s, "ari": adjusted_rand_score(y, lab)}
            for ind, (f, _) in INDICES.items():
                t0 = time.perf_counter()
                r[ind] = f(X, lab)
                tempos.append({"base": nome, "n": len(X), "indice": ind, "ms": (time.perf_counter() - t0) * 1000})
            rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(RES / "todas_execucoes.csv", index=False)
media = df.drop(columns="seed").groupby(["base", "k"]).agg(["mean", "std"])
media.to_csv(RES / "media_por_base_k.csv")

escolhas = []
for nome, (_, _, k_real) in dados.items():
    m = df[df.base == nome].drop(columns="base").groupby("k").mean()
    linha = {"base": nome, "k_real": k_real, "k_melhor_ari": int(m.ari.idxmax())}
    for ind, (_, sentido) in INDICES.items():
        k_ind = int(m[ind].idxmax() if sentido == "max" else m[ind].idxmin())
        linha[f"k_{ind}"] = k_ind
        linha[f"ari_{ind}"] = float(m.loc[k_ind, "ari"])
    linha["ari_k_real"] = float(m.loc[k_real, "ari"])
    escolhas.append(linha)
escolhas = pd.DataFrame(escolhas)
escolhas.to_csv(RES / "k_escolhido.csv", index=False)

corr = []
for nome in dados:
    d = df[df.base == nome]
    linha = {"base": nome}
    for ind, (_, sentido) in INDICES.items():
        rho, p = spearmanr(d[ind], d.ari)
        linha[ind] = float(-rho if sentido == "min" else rho)
    corr.append(linha)
corr = pd.DataFrame(corr)
corr.to_csv(RES / "spearman_indice_ari.csv", index=False)

concord = []
for nome in dados:
    m = df[df.base == nome].drop(columns="base").groupby("k").mean()
    r_sd, _ = spearmanr(m.silhueta, -m.davies_bouldin)
    r_sc, _ = spearmanr(m.silhueta, m.calinski_harabasz)
    r_dc, _ = spearmanr(-m.davies_bouldin, m.calinski_harabasz)
    concord.append({"base": nome, "sil_db": r_sd, "sil_ch": r_sc, "db_ch": r_dc})
concord = pd.DataFrame(concord)
concord.to_csv(RES / "concordancia_entre_indices.csv", index=False)

tempo = pd.DataFrame(tempos).groupby(["base", "n", "indice"]).ms.mean().unstack()
tempo.to_csv(RES / "tempo_ms.csv")

# Figura 1: bases com rótulos reais (linha 1) e k-means com k real (linha 2)
marc = ["o", "s", "^", "D"]
tons = ["0.0", "0.4", "0.7", "1.0"]
nomes2d = [n for n in dados if "Wine" not in n]
fig, ax = plt.subplots(2, 4, figsize=(10, 5))
for j, nome in enumerate(nomes2d):
    X, y, k_real = dados[nome]
    km = KMeans(n_clusters=k_real, init="k-means++", n_init=10, random_state=0).fit_predict(X)
    for i, lab in enumerate([y, km]):
        a = ax[i, j]
        for c in range(k_real):
            sel = lab == c
            a.scatter(X[sel, 0], X[sel, 1], marker=marc[c], c=tons[c], edgecolors="black", linewidths=0.3, s=8)
        a.set_xticks([]); a.set_yticks([])
        if i == 0:
            a.set_title(f"{nome} (k={k_real})")
        else:
            a.set_title(f"K-means, ARI={adjusted_rand_score(y, km):.2f}")
fig.tight_layout()
fig.savefig(FIG / "bases_sinteticas.png")
plt.close(fig)

# Figura 2: índices normalizados por k
estilo = {"silhueta": ("o", "-", "Silhueta"), "davies_bouldin": ("s", "--", "Davies-Bouldin (invertido)"),
          "calinski_harabasz": ("^", ":", "Calinski-Harabasz"), "ari": ("x", "-.", "ARI (referência)")}
fig, ax = plt.subplots(1, 5, figsize=(12, 2.9), sharey=True)
for a, nome in zip(ax, dados):
    m = df[df.base == nome].drop(columns="base").groupby("k").mean()
    k_real = dados[nome][2]
    for col, (mk, ls, rot) in estilo.items():
        v = -m[col] if col == "davies_bouldin" else m[col]
        v = (v - v.min()) / (v.max() - v.min())
        a.plot(m.index, v, color="0.5" if col == "ari" else "black", marker=mk, linestyle=ls, label=rot, markersize=4)
    a.axvline(k_real, color="0.6", linewidth=3, alpha=0.4)
    a.set(title=nome, xlabel="k")
    a.grid(alpha=0.3)
ax[0].set_ylabel("Valor normalizado (1 = melhor)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "indices_por_k.png")
plt.close(fig)

pd.set_option("display.width", 250)
print(escolhas.round(3).to_string())
print(corr.round(3).to_string())
print(concord.round(3).to_string())
print(tempo.round(2).to_string())
cols = [("silhueta", "mean"), ("davies_bouldin", "mean"), ("calinski_harabasz", "mean"), ("ari", "mean"),
        ("silhueta", "std"), ("ari", "std")]
print(media[cols].round(3).to_string())
