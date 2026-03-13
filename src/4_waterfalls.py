# %%
import numpy as np
from pathlib import Path
import shap
import duckdb
from icecream import ic
import matplotlib.pyplot as plt
import pickle


# %% Path resolution
CWD = Path(__file__).resolve().parent if "__file__" in locals() else Path.cwd()
PRJ = CWD.parent if CWD.name == "src" else CWD
ARTIFACTS = PRJ / "artifacts"
PLOTS = PRJ / "artifacts" / "plots"
ARTIFACTS.mkdir(exist_ok=True)
PLOTS.mkdir(exist_ok=True)
DB = PRJ / "sentiment.duckdb"

# %% ── Load SV ───────────────────────────────
with open(ARTIFACTS / "shap_results_raw.pkl", "rb") as f:
    sv_raw = pickle.load(f)

# %% ── Load reviews ───────────────────────────────────────────────────────────
N = 60
with duckdb.connect(DB) as con:
    sample = (
        con.execute(f"SELECT text FROM reviews LIMIT {N}").fetchdf()["text"].tolist()
    )
_ = ic(len(sample))

# %% Most negative
fx = sv_raw.base_values + sv_raw.values.sum()
most_negative_idx = int(np.argmin(fx))
print(f"Sample {most_negative_idx}: {sample[most_negative_idx]}")

# %% Another way
negative_indices = np.where(fx < 0.5)[0]
positive_indices = np.where(fx > 0.5)[0]
print(f"Negative samples: {negative_indices}")
for idx in negative_indices:
    print(f"  Sample {idx}: {sample[idx]}")

# %%
# Get values for negative samples
negative_values = [sv_raw.values[i] for i in negative_indices]
# std per sample
stds = np.array([v.std() for v in negative_values])
most_conflicted_idx = negative_indices[np.argmax(stds)]

print(f"Most conflicted: sample {most_conflicted_idx}")
print(sample[most_conflicted_idx])

# %%
least_conflicted_idx = negative_indices[np.argmin(stds)]
print(f"Least conflicted: sample {least_conflicted_idx}")
print(sample[least_conflicted_idx])


# %% ── Plots ──────────────────────────────────────────────────────────────────
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS / filename, dpi=150)
    plt.close()
    ic(f"Saved → {filename}")


# idx = most_conflicted_idx
# idx = most_negative_idx
# idx = 50
idx = 40
# idx = least_conflicted_idx
shap.plots.waterfall(sv_raw[idx], max_display=20, show=False)
plt.title(f"Waterfall — most negative sample {idx}")
save_plot(PLOTS / f"shap_waterfall_most_neg_sample{idx}.png")

# %%
