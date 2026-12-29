import sys, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score as sil, davies_bouldin_score as dbi, adjusted_rand_score as ari

F = ["Hp", "Torque_Nm", "Fuel_Eco_km/l", "0_100", "Curb_W_kg"]
path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "SUVs_Ranker_Table.csv"
out = "hasil_revisi"; os.makedirs(out, exist_ok=True)

d = pd.read_csv(path); d = d[d["Category"].astype(str).str.upper() == "SUV"].copy()
for c in F: d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=F).reset_index(drop=True)
X = StandardScaler().fit_transform(d[F]); n = len(X)
km = lambda k, Z=X, s=42, ni=10: KMeans(k, init="k-means++", n_init=ni, random_state=s).fit(Z)
print(f"n = {n}")

# ---------- 1. K = 4 vs K = 5 ----------
rows = []
rng = np.random.default_rng(0)
for k in (4, 5):
    m = km(k); lab = m.labels_
    seed_ari = [ari(lab, km(k, s=s).labels_) for s in range(100, 120)]
    seed50 = [ari(lab, km(k, s=s, ni=50).labels_) for s in range(200, 230)]
    boot = []
    for b in range(50):
        idx = rng.choice(n, int(.8 * n), replace=False)
        boot.append(ari(lab[idx], KMeans(k, init="k-means++", n_init=10, random_state=b).fit(X[idx]).labels_))
    rows.append(dict(K=k, WCSS=m.inertia_, Silhouette=sil(X, lab), DBI=dbi(X, lab),
                     ARI_seed_mean=np.mean(seed_ari), ARI_seed_min=np.min(seed_ari),
                     ARI_ninit50_mean=np.mean(seed50), ARI_ninit50_min=np.min(seed50),
                     ARI_bootstrap80_mean=np.mean(boot), ARI_bootstrap80_sd=np.std(boot)))
t1 = pd.DataFrame(rows).round(3); t1.to_csv(f"{out}/table_k4_vs_k5.csv", index=False); print("\n== K=4 vs K=5 ==\n", t1.T)
l4, l5 = km(4).labels_, km(5).labels_
print("ARI K4 vs K5 =", round(ari(l4, l5), 3)); print(pd.crosstab(l5, l4, rownames=["K5"], colnames=["K4"]))
d["c4"], d["c5"] = l4, l5
print(d.groupby("c4").agg(n=("Hp", "size"), Hp=("Hp", "mean"), acc=("0_100", "mean"), price=("Price_dhs", "mean")).round(1))
print(d.groupby("c5").agg(n=("Hp", "size"), Hp=("Hp", "mean"), acc=("0_100", "mean"), price=("Price_dhs", "mean")).round(1))
# random-seed stability reported in Table 9 (seeds 0-19)
s0 = [ari(l5, km(5, s=s).labels_) for s in range(20)]
print("K=5 ARI, seeds 0-19: min", round(min(s0), 3), "max", round(max(s0), 3), "mean", round(np.mean(s0), 3))
# local optima
single = [KMeans(5, init="k-means++", n_init=1, random_state=s).fit(X).inertia_ for s in range(500)]
print("K=5: WCSS dilaporkan =", round(km(5).inertia_, 3), "| terendah dari 500 run tunggal =", round(min(single), 3))

# ---------- 2. Gap statistic ----------
B = 50; mn, mx = X.min(0), X.max(0); gaps, sk = [], []
for k in range(1, 11):
    wk = np.log(KMeans(k, init="k-means++", n_init=10, random_state=0).fit(X).inertia_); ref = []
    for b in range(B):
        R = rng.uniform(mn, mx, size=X.shape); ref.append(np.log(KMeans(k, init="k-means++", n_init=10, random_state=0).fit(R).inertia_))
    gaps.append(np.mean(ref) - wk); sk.append(np.std(ref) * np.sqrt(1 + 1 / B))
kg = next((k for k in range(1, 10) if gaps[k - 1] >= gaps[k] - sk[k]), None)
pd.DataFrame(dict(K=range(1, 11), Gap=np.round(gaps, 3), s=np.round(sk, 3))).to_csv(f"{out}/table_gap.csv", index=False)
print("\n== Gap statistic ==\n", np.round(gaps, 3), "| K (aturan Tibshirani) =", kg, "| argmax =", int(np.argmax(gaps)) + 1)

# ---------- 3. Robustness: PCA, fitur, algoritma ----------
def stat(name, Z, lab, k):
    return dict(Metode=name, K=k, Silhouette=round(sil(Z, lab), 3), DBI=round(dbi(Z, lab), 3), ARI_vs_ref=round(ari(l5, lab), 3))
R = [stat("K-Means, lima fitur (acuan)", X, l5, 5), stat("K-Means, lima fitur", X, l4, 4)]
p = PCA().fit(X); print("\nPCA varians kumulatif:", np.round(np.cumsum(p.explained_variance_ratio_), 3))
for nc in (2, 3):
    Z = PCA(nc).fit_transform(X); R.append(stat(f"K-Means pada {nc} PC", Z, km(5, Z).labels_, 5))
for name, cols in {"K-Means tanpa torsi": [f for f in F if f != "Torque_Nm"], "K-Means tanpa tenaga (Hp)": [f for f in F if f != "Hp"]}.items():
    Z = StandardScaler().fit_transform(d[cols]); R.append(stat(name, Z, km(5, Z).labels_, 5))
Xw = X * np.sqrt(np.array([.5, .5, 1, 1, 1])); R.append(stat("K-Means, bobot Hp dan torsi x0,5", Xw, km(5, Xw).labels_, 5))
R.append(stat("Ward linkage", X, AgglomerativeClustering(5, linkage="ward").fit_predict(X), 5))
R.append(stat("Gaussian mixture (full)", X, GaussianMixture(5, covariance_type="full", n_init=5, random_state=0).fit(X).predict(X), 5))
t2 = pd.DataFrame(R); t2.to_csv(f"{out}/table_robustness.csv", index=False); print("\n== Robustness ==\n", t2.to_string(index=False))
bic = [GaussianMixture(k, covariance_type="full", n_init=5, random_state=0).fit(X).bic(X) for k in range(1, 9)]
print("BIC GMM (full), K=1..8:", [round(b) for b in bic], "-> K minimum =", int(np.argmin(bic)) + 1)

# ---------- 4. Manfaat klaster pada rekomendasi (kueri bawaan) ----------
rec = d[(d.Hp >= 200) & (d["Fuel_Eco_km/l"] >= 12)]
g = rec.groupby("c5").agg(n=("Hp", "size"), harga_rata2=("Price_dhs", "mean"), hp=("Hp", "mean"), kmpl=("Fuel_Eco_km/l", "mean")).round(1)
g.to_csv(f"{out}/table_recommender_segments.csv"); print(f"\n== Kueri bawaan (>=200 hp, >=12 km/l): {len(rec)} SUV ==\n", g)