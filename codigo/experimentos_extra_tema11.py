import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from bases_tema11 import BASES, base_alongada, base_compacta, base_nao_convexa

BASE = Path(__file__).resolve().parent.parent
FIG = BASE / "figuras-tema11"
RES = BASE / "resultados-tema11"
KS = range(2, 9)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300})
pd.set_option("display.width", 250)


def indices(X, lab):
    return {"silhueta": silhouette_score(X, lab), "davies_bouldin": davies_bouldin_score(X, lab),
            "calinski_harabasz": calinski_harabasz_score(X, lab)}


def k_escolhido(tab):
    return {"silhueta": int(tab.silhueta.idxmax()), "davies_bouldin": int(tab.davies_bouldin.idxmin()),
            "calinski_harabasz": int(tab.calinski_harabasz.idxmax())}


# Experimento 1: grau de sobreposição
CENTROS_A = [[-2.509, 9.014], [4.64, 1.973], [-6.88, -6.88], [-8.838, 7.324]]
STDS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
REPS = 30
linhas = []
for std in STDS:
    for r in range(REPS):
        X, y = make_blobs(n_samples=1000, centers=CENTROS_A, cluster_std=std, random_state=1000 + r)
        X = StandardScaler().fit_transform(X)
        tab = {}
        for k in KS:
            lab = KMeans(n_clusters=k, n_init=10, random_state=r).fit_predict(X)
            tab[k] = indices(X, lab) | {"ari": adjusted_rand_score(y, lab)}
        tab = pd.DataFrame(tab).T
        esc = k_escolhido(tab)
        linhas.append({"std": std, "rep": r, "ari_k4": tab.loc[4, "ari"], "sil_k4": tab.loc[4, "silhueta"]}
                      | {f"acerto_{i}": esc[i] == 4 for i in esc} | {f"k_{i}": esc[i] for i in esc})
sobre = pd.DataFrame(linhas)
sobre.to_csv(RES / "sobreposicao_execucoes.csv", index=False)
res_sobre = sobre.drop(columns="rep").groupby("std").agg(["mean", "std"])
res_sobre.to_csv(RES / "sobreposicao_resumo.csv")
print(res_sobre[[("acerto_silhueta", "mean"), ("acerto_davies_bouldin", "mean"),
                 ("acerto_calinski_harabasz", "mean"), ("ari_k4", "mean"), ("ari_k4", "std"),
                 ("sil_k4", "mean")]].round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(11, 2.9))
estilo = {"silhueta": ("o", "-", "Silhueta"), "davies_bouldin": ("s", "--", "Davies-Bouldin"),
          "calinski_harabasz": ("^", ":", "Calinski-Harabasz")}
for col, (mk, ls, rot) in estilo.items():
    ax[0].plot(STDS, res_sobre[(f"acerto_{col}", "mean")] * 100, color="black", marker=mk, linestyle=ls, label=rot)
ax[0].set(xlabel="Desvio padrão dos grupos", ylabel="Acerto de k = 4 (%)", ylim=(-5, 105))
ax[0].legend(fontsize=7, frameon=False, loc="center left")
ax[1].errorbar(STDS, res_sobre[("ari_k4", "mean")], yerr=res_sobre[("ari_k4", "std")], color="black",
               marker="x", capsize=3)
ax[1].set(xlabel="Desvio padrão dos grupos", ylabel="ARI do k-means com k = 4", ylim=(0, 1.05))
for a in ax[:2]:
    a.grid(alpha=0.3)
for std, mk in zip([1.0, 2.5, 4.0], ["o", "s", "^"]):
    X, _ = make_blobs(n_samples=1000, centers=CENTROS_A, cluster_std=std, random_state=1000)
    ax[2].scatter(*X.T, s=3, c="black" if std == 1.0 else ("0.45" if std == 2.5 else "0.75"),
                  marker=mk, label=f"desvio {std}")
ax[2].set_xticks([]); ax[2].set_yticks([])
ax[2].legend(fontsize=7, markerscale=3, frameon=False)
ax[2].set_title("Exemplos de sobreposição")
fig.tight_layout()
fig.savefig(FIG / "sobreposicao.png")
plt.close(fig)

# Experimento 2: diagrama de silhueta
casos = [("A. Compacta, k = 4", base_compacta, 4), ("B. Alongada, k = 3", base_alongada, 3),
         ("D. Não convexa, k = 2", base_nao_convexa, 2), ("D. Não convexa, k = 6", base_nao_convexa, 6)]
fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
diag = []
for a, (titulo, fn, k) in zip(ax, casos):
    X, y = fn()
    X = StandardScaler().fit_transform(X)
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    s = silhouette_samples(X, lab)
    base_y = 0
    for c in range(k):
        v = np.sort(s[lab == c])
        a.fill_betweenx(np.arange(base_y, base_y + len(v)), 0, v, color="0.35" if c % 2 == 0 else "0.7")
        a.text(-0.08, base_y + len(v) / 2, str(c + 1), fontsize=7, ha="right", va="center")
        diag.append({"caso": titulo, "grupo": c + 1, "n": len(v), "media": v.mean(), "min": v.min(),
                     "frac_neg": (v < 0).mean()})
        base_y += len(v) + 15
    a.axvline(s.mean(), color="black", linestyle="--", linewidth=1)
    a.set(title=f"{titulo}\nmédia = {s.mean():.2f}", xlabel="s(i)", xlim=(-0.3, 1))
    a.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "diagrama_silhueta.png")
plt.close(fig)
diag = pd.DataFrame(diag)
diag.to_csv(RES / "diagrama_silhueta.csv", index=False)
print(diag.round(3).to_string())

# Experimento 3: índices aplicados ao gabarito e a outros algoritmos
part = []
for nome_base, fn, k in [("B. Alongada", base_alongada, 3), ("D. Não convexa", base_nao_convexa, 2)]:
    X, y = fn()
    X = StandardScaler().fit_transform(X)
    cand = {
        "Rótulos verdadeiros": y,
        f"K-means (k = {k})": KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X),
        f"GMM covariância completa (k = {k})": GaussianMixture(n_components=k, covariance_type="full",
                                                              n_init=5, random_state=0).fit(X).predict(X),
        f"Hierárquico ligação simples (k = {k})": AgglomerativeClustering(n_clusters=k, linkage="single").fit_predict(X),
        "DBSCAN": DBSCAN(eps=0.25 if "D." in nome_base else 0.2, min_samples=10).fit_predict(X),
    }
    for metodo, lab in cand.items():
        ok = lab >= 0
        n_grupos = len(set(lab[ok]))
        linha = {"base": nome_base, "metodo": metodo, "grupos": n_grupos, "ruido": int((~ok).sum()),
                 "ari": adjusted_rand_score(y, lab)}
        if n_grupos >= 2:
            linha |= indices(X[ok], lab[ok])
        part.append(linha)
part = pd.DataFrame(part)
part.to_csv(RES / "gabarito_outros_algoritmos.csv", index=False)
print(part.round(3).to_string())

# Experimento 4: silhueta por amostragem
NS = [1000, 5000, 10000, 20000, 40000]
AMOSTRAS = [500, 1000, 2000, 5000]
amos = []
for n in NS:
    X, _ = make_blobs(n_samples=n, centers=4, cluster_std=1.5, random_state=3)
    X = StandardScaler().fit_transform(X)
    lab = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X)
    t0 = time.perf_counter()
    exato = silhouette_score(X, lab)
    t_exato = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter(); davies_bouldin_score(X, lab); t_db = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter(); calinski_harabasz_score(X, lab); t_ch = (time.perf_counter() - t0) * 1000
    for m in AMOSTRAS:
        if m >= n:
            continue
        erros, ts = [], []
        for r in range(30):
            t0 = time.perf_counter()
            est = silhouette_score(X, lab, sample_size=m, random_state=r)
            ts.append((time.perf_counter() - t0) * 1000)
            erros.append(est - exato)
        erros = np.array(erros)
        amos.append({"n": n, "amostra": m, "exato": exato, "t_exato_ms": t_exato, "t_db_ms": t_db, "t_ch_ms": t_ch,
                     "erro_medio": erros.mean(), "erro_dp": erros.std(ddof=1), "erro_abs_max": np.abs(erros).max(),
                     "t_amostra_ms": np.mean(ts)})
amos = pd.DataFrame(amos)
amos.to_csv(RES / "silhueta_amostragem.csv", index=False)
print(amos.round(4).to_string())

# Experimento 5: método do cotovelo
cot = []
fig, ax = plt.subplots(1, 5, figsize=(12, 2.6))
for a, (nome, (fn, k_real)) in zip(ax, BASES.items()):
    X, y = fn()
    X = StandardScaler().fit_transform(X)
    inercia = pd.Series({k: KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 9)})
    ks = inercia.index.to_numpy(dtype=float)
    xn = (ks - ks.min()) / (ks.max() - ks.min())
    yn = (inercia.values - inercia.min()) / (inercia.max() - inercia.min())
    dist = (1 - xn) - yn
    k_cot = int(ks[np.argmax(dist)])
    cot.append({"base": nome, "k_real": k_real, "k_cotovelo": k_cot,
                "queda_pct_k_real": float(1 - inercia[k_real] / inercia[k_real - 1])})
    a.plot(inercia.index, inercia.values, color="black", marker="o", markersize=3)
    a.axvline(k_real, color="0.6", linewidth=3, alpha=0.4)
    a.scatter([k_cot], [inercia[k_cot]], s=60, facecolors="none", edgecolors="black")
    a.set(title=nome, xlabel="k")
    a.grid(alpha=0.3)
ax[0].set_ylabel("Inércia (SSE)")
fig.tight_layout()
fig.savefig(FIG / "cotovelo.png")
plt.close(fig)
cot = pd.DataFrame(cot)
cot.to_csv(RES / "cotovelo.csv", index=False)
print(cot.round(3).to_string())
