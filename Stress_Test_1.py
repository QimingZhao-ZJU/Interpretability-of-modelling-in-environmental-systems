"""
Stress Test 1: sensitivity of SHAP attribution to correlated predictors.

Daily PM2.5 in Zibo, China (2017-2021). A random forest is trained on all 44 predictors
and on a reduced set of 17 predictors (correlated predictors removed, Pearson |r| > 0.7,
previous PM2.5 retained). Both models are retrained with ten random seeds to separate the
effect of predictor removal from that of model retraining.

Outputs (in the output folder):
    Table_SX_seed_vs_removal.csv    mean |SHAP| (mean ± SD over seeds), full vs reduced
    Figure_SX_dependence.png        SHAP dependence plots before/after feature removal

Usage:
    python stress_test_1.py PM2.5_EN.xlsx output_folder
Requirements: numpy, pandas, openpyxl, scikit-learn, shap, matplotlib
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = sys.argv[1] if len(sys.argv) > 1 else "PM2.5_EN.xlsx"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results"); OUT.mkdir(exist_ok=True)

TARGET = "PM2.5 (μg/m3)"
SEEDS = range(10)            # random seeds for model retraining
SPLIT_SEED = 42              # fixed data split: train/validation/test = 7:2:1
CORR_THRESHOLD = 0.7

# Reduced predictor set: no pair of retained predictors has Pearson |r| > 0.7
# (previous PM2.5 retained as the leading predictor).
REDUCED = [
    "Previous PM2.5", "Previous SO2", "Previous CO", "Snowfall (mm)",
    "Snow depth (mm of water equivalent)", "Relative humidity (%)",
    "Meridional wind speed (V, m/s)", "Zonal wind speed (U, m/s)", "Max gust speed (m/s)",
    "Low cloud cover (lcc)", "Total cloud cover (tcc)", "UV intensity (J/m2)",
    "Subsurface runoff (mm)", "K index (K)", "CAPE (J/kg)", "NOx emissions (t)", "PM emissions (t)",
]

# ---------------------------------------------------------------- data
df = pd.read_excel(DATA, sheet_name="Sheet1")
y = df[TARGET].to_numpy(float)
X_full = df.drop(columns=TARGET)
X_red = X_full[REDUCED]
print(f"Samples: {len(y)}, predictors: full {X_full.shape[1]}, reduced {X_red.shape[1]}")

# check the correlation rule for the reduced set (excluding previous PM2.5)
C = X_red.drop(columns="Previous PM2.5").corr().abs().to_numpy()
print("Max |r| within reduced set (excl. previous PM2.5): %.2f" % C[np.triu_indices_from(C, 1)].max())

idx = np.arange(len(y))
idx_train, idx_rest = train_test_split(idx, test_size=0.3, random_state=SPLIT_SEED)
idx_val, idx_test = train_test_split(idx_rest, test_size=1/3, random_state=SPLIT_SEED)
print(f"Train/validation/test: {len(idx_train)}/{len(idx_val)}/{len(idx_test)}")

# ---------------------------------------------------------------- models
def fit_and_explain(X, seed):
    """Random forest (scikit-learn defaults) + TreeExplainer on the test set."""
    model = RandomForestRegressor(random_state=seed, n_jobs=-1)
    model.fit(X.iloc[idx_train], y[idx_train])
    r2 = r2_score(y[idx_test], model.predict(X.iloc[idx_test]))
    sv = shap.TreeExplainer(model).shap_values(X.iloc[idx_test])
    return r2, sv

results = {}
for name, X in [("full", X_full), ("reduced", X_red)]:
    r2s, imps, sv0 = [], [], None
    for s in SEEDS:
        r2, sv = fit_and_explain(X, s)
        r2s.append(r2); imps.append(np.abs(sv).mean(axis=0))
        if s == 0: sv0 = sv
    results[name] = {"r2": np.array(r2s), "imp": pd.DataFrame(imps, columns=X.columns), "sv": sv0}
    r = results[name]["r2"]
    print(f"{name:8s} test R2 = {r.mean():.3f} (range {r.min():.3f}-{r.max():.3f})")

# ---------------------------------------------------------------- Table SX
fi, ri = results["full"]["imp"], results["reduced"]["imp"]
tab = pd.DataFrame({
    "Full model": [f"{fi[c].mean():.2f} ± {fi[c].std():.2f}" for c in REDUCED],
    "Reduced model": [f"{ri[c].mean():.2f} ± {ri[c].std():.2f}" for c in REDUCED],
    "Change (%)": [round((ri[c].mean() / fi[c].mean() - 1) * 100) for c in REDUCED],
    "Outside seed range": [(ri[c].min() > fi[c].max()) or (ri[c].max() < fi[c].min()) for c in REDUCED],
    "Rank full": fi.mean().rank(ascending=False)[REDUCED].astype(int).to_numpy(),
    "Rank reduced": ri.mean().rank(ascending=False)[REDUCED].astype(int).to_numpy(),
}, index=REDUCED)
tab = tab.loc[ri.mean().sort_values(ascending=False).index]
tab.index.name = "Predictor"
tab.to_csv(OUT / "Table_SX_seed_vs_removal.csv", encoding="utf-8-sig")
print(tab)
print(f"{tab['Outside seed range'].sum()} of {len(tab)} retained predictors outside seed-to-seed range")

# ---------------------------------------------------------------- Figure SX
plt.rcParams.update({"font.size": 14, "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black"})
feats = list(tab.index[:8])
fig, axs = plt.subplots(2, 4, figsize=(18, 9))
for k, (ax, c) in enumerate(zip(axs.flat, feats)):
    jf, jr = list(X_full.columns).index(c), list(X_red.columns).index(c)
    scale = 1e-6 if c.startswith("UV intensity") else 1
    a = ax.scatter(X_full.iloc[idx_test][c] * scale, results["full"]["sv"][:, jf], s=12, alpha=.55, c="#4C72B0")
    b = ax.scatter(X_red.iloc[idx_test][c] * scale, results["reduced"]["sv"][:, jr], s=12, alpha=.55, c="#DD8452")
    ax.axhline(0, c="grey", lw=.8)
    ax.set_xlabel(c.replace("(J/m2)", "(×10$^6$ J/m²)") if scale != 1 else c)
    if k % 4 == 0: ax.set_ylabel("SHAP value (μg/m³)")
    ax.text(0.01, 0.99, f"({'abcdefgh'[k]})", transform=ax.transAxes, va="top", ha="left",
            fontsize=20, fontweight="bold")
fig.legend([a, b], [f"All predictors ({X_full.shape[1]})", f"Reduced predictors ({X_red.shape[1]})"],
           loc="upper center", ncol=2, frameon=False, markerscale=2.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "Figure_SX_dependence.png", dpi=300)
print("Saved results to", OUT.resolve())
