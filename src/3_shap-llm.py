# %% Load Modules
from utils import get_inference_sentiment
from pathlib import Path
import duckdb
from llama_cpp import Llama
from icecream import ic
import shap
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import numpy as np
import pickle

# %% Path resolution
CWD = Path(__file__).resolve().parent if "__file__" in locals() else Path.cwd()
PRJ = CWD.parent if CWD.name == "src" else CWD
ARTIFACTS = PRJ / "artifacts"
PLOTS = PRJ / "artifacts" / "plots"
ARTIFACTS.mkdir(exist_ok=True)
PLOTS.mkdir(exist_ok=True)
DB = PRJ / "sentiment.duckdb"

# %% ── Load LLM ───────────────────────────────────────────────────────────────
llm = Llama(
    model_path=(
        PRJ
        / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    ).as_posix(),
    n_gpu_layers=-1,
    n_ctx=4096,
    verbose=False,
)

# %% ── Init llm_calls cache table ─────────────────────────────────────────────
# with duckdb.connect(DB) as con:
#     con.execute("""
#         CREATE TABLE IF NOT EXISTS llm_calls (
#             text        TEXT PRIMARY KEY,
#             sentiment   INTEGER,
#             created_at  TIMESTAMP DEFAULT current_timestamp
#         )
#     """)

# %% ── Load reviews ───────────────────────────────────────────────────────────
N = 60
with duckdb.connect(DB) as con:
    sample_reviews = (
        con.execute(f"SELECT text FROM reviews LIMIT {N}").fetchdf()["text"].tolist()
    )
_ = ic(len(sample_reviews))


# %% ── Cached predict fn ──────────────────────────────────────────────────────
def predict_text(texts) -> np.ndarray:
    results = []
    for text in tqdm(texts, desc="LLM calls", leave=False):
        text = text.lower()
        with duckdb.connect(DB) as con:
            cached = con.execute(
                "SELECT sentiment FROM llm_calls WHERE text = ?", [text]
            ).fetchone()

        if cached is not None:
            results.append(int(cached[0]))
        else:
            sentiment = get_inference_sentiment(llm, text, retry=False)
            value = int(sentiment) if sentiment is not None else 0
            with duckdb.connect(DB) as con:
                con.execute(
                    "INSERT OR REPLACE INTO llm_calls (text, sentiment) VALUES (?, ?)",
                    [text, value],
                )
            results.append(value)

    return np.array(results, dtype=np.float64)


# %% ── SHAP PartitionExplainer ────────────────────────────────────────────────
masker = shap.maskers.Text(tokenizer=r"\W+", collapse_mask_token=True)
explainer = shap.Explainer(predict_text, masker)

# %% ── Run SHAP ───────────────────────────────────────────────────────────────
sample = [r.lower() for r in sample_reviews]
sv_raw = explainer(sample)


with open(ARTIFACTS / "shap_results_raw.pkl", "wb") as f:
    pickle.dump(sv_raw, f)
ic("Saved shap_results_raw.pkl")


# %% ── Pad ragged Explanation to uniform shape ────────────────────────────────
def pad_explanation(sv):
    all_tokens = list(
        dict.fromkeys(t.lower() for tokens in sv.feature_names for t in tokens)
    )
    n_samples = len(sv)
    n_features = len(all_tokens)
    token_idx = {t: i for i, t in enumerate(all_tokens)}

    values_padded = np.zeros((n_samples, n_features), dtype=np.float64)
    data_padded = np.zeros(
        (n_samples, n_features), dtype=np.float64
    )  # 1 = token present

    for i, (vals, tokens) in enumerate(zip(sv.values, sv.feature_names)):
        for j, token in enumerate(tokens):
            col = token_idx[token.lower()]
            values_padded[i, col] += vals[j]  # sum duplicates instead of overwrite
            data_padded[i, col] = 1.0  # presence flag stays as-is

    return shap.Explanation(
        values=values_padded,
        base_values=sv.base_values,
        data=data_padded,
        feature_names=all_tokens,
    )


sv = pad_explanation(sv_raw)

# %% ── Save artifacts ─────────────────────────────────────────────────────────
np.savez(
    ARTIFACTS / "shap_results.npz",
    values=sv.values,
    base_values=sv.base_values,
    data=sv.data,
)
np.save(ARTIFACTS / "shap_feature_names.npy", sv.feature_names)
ic("Saved shap_results.npz + shap_feature_names.npy")

# %% ── Load artifacts (reconstruct Explanation) ───────────────────────────────
d = np.load(ARTIFACTS / "shap_results.npz", allow_pickle=True)
feature_names = np.load(
    ARTIFACTS / "shap_feature_names.npy", allow_pickle=True
).tolist()

sv = shap.Explanation(
    values=d["values"],
    base_values=d["base_values"],
    data=d["data"],
    feature_names=feature_names,
)


# %% ── Plots ──────────────────────────────────────────────────────────────────
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS / filename, dpi=150)
    plt.close()
    ic(f"Saved → {filename}")


# 1. Bar
print("[1/6] Bar plot...")
shap.plots.bar(sv, max_display=20, show=False)
plt.title("Bar Plot — sentiment")
save_plot("shap_bar.png")

# 2. Beeswarm
print("[2/6] Beeswarm plot...")
shap.plots.beeswarm(sv, max_display=20, show=False)
plt.title("Beeswarm Plot — sentiment")
save_plot("shap_beeswarm.png")

# 3. Summary
print("[3/6] Summary plot...")
shap.summary_plot(
    sv.values,
    sv.data,
    feature_names=sv.feature_names,
    max_display=20,
    show=False,
)
plt.title("Summary Plot — sentiment")
save_plot("shap_summary.png")

# 4. Waterfall (sample 0)
print("[4/6] Waterfall plot...")
shap.plots.waterfall(sv[0], max_display=20, show=False)
plt.title("Waterfall Plot — sample 0")
save_plot("shap_waterfall.png")

# 5. Decision
print("[5/6] Decision plot...")
shap.decision_plot(
    sv.base_values[0],
    sv.values,
    features=sv.data,
    feature_names=list(sv.feature_names),
    feature_display_range=slice(-1, -21, -1),
    show=False,
)
plt.title("Decision Plot — sentiment")
save_plot("shap_decision.png")

# 6. Heatmap
print("[6/6] Heatmap plot...")
shap.plots.heatmap(sv, max_display=20, show=False)
plt.title("Heatmap Plot — sentiment")
save_plot("shap_heatmap.png")

print(f"\nDone! All plots saved to {PLOTS}")
