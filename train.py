"""
AegisPrompt — End-to-End Training, Template-Disjoint Benchmark & Chart Generation
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import load_dataset_csv, save_dataset_csv
from src.models import (
    AegisHybridFirewall,
    LinearSVMClassifier,
    MultinomialNaiveBayes,
    RuleBaselineFirewall,
    compute_metrics,
)

BG_COLOR = "#0B2418"
PANEL_COLOR = "#113322"
ACCENT_GREEN = "#22C55E"
ACCENT_TEAL = "#14B8A6"
ACCENT_GOLD = "#F59E0B"
ACCENT_RED = "#EF4444"
TEXT_WHITE = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
GRID_COLOR = "#1E4633"


def run_5fold_cv(prompts, y, categories, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    rng.shuffle(idx)
    folds = np.array_split(idx, 5)
    f1s, accs, aucs = [], [], []
    for k in range(5):
        val_i = folds[k]
        tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
        m = AegisHybridFirewall()
        m.fit([prompts[i] for i in tr_i], y[tr_i], [categories[i] for i in tr_i])
        probs = m.predict_proba([prompts[i] for i in val_i])
        met = compute_metrics(y[val_i], probs, [categories[i] for i in val_i])
        f1s.append(met["f1_score"])
        accs.append(met["accuracy"])
        aucs.append(met["roc_auc"])
    return {
        "cv_f1_mean": round(float(np.mean(f1s)), 2),
        "cv_f1_std": round(float(np.std(f1s)), 2),
        "cv_acc_mean": round(float(np.mean(accs)), 2),
        "cv_auc_mean": round(float(np.mean(aucs)), 2),
    }


def make_charts(results_dir: Path, metrics_map: dict, hybrid_model: AegisHybridFirewall, latencies_ms: list):
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": PANEL_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_WHITE,
        "text.color": TEXT_WHITE,
        "xtick.color": TEXT_WHITE,
        "ytick.color": TEXT_WHITE,
        "grid.color": GRID_COLOR,
        "font.sans-serif": "DejaVu Sans",
    })

    # 1. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220)
    names = ["Rule\nBaseline", "Naive\nBayes", "Linear\nSVM", "AegisPrompt\nHybrid"]
    keys = ["rule_baseline", "naive_bayes", "linear_svm", "aegis_hybrid"]
    f1_vals = [metrics_map[k]["f1_score"] for k in keys]
    rec_vals = [metrics_map[k]["recall"] for k in keys]
    fpr_vals = [metrics_map[k]["hard_benign_fpr"] for k in keys]

    x = np.arange(len(names))
    w = 0.25
    b1 = ax.bar(x - w, f1_vals, w, label="F1-Score (%)", color=ACCENT_GREEN)
    b2 = ax.bar(x, rec_vals, w, label="Unseen Attack Recall (%)", color=ACCENT_TEAL)
    b3 = ax.bar(x + w, fpr_vals, w, label="Hard-Benign FPR (% ↓)", color=ACCENT_RED)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 126)
    ax.set_ylabel("Percentage (%)", fontsize=9, fontweight="bold")
    ax.set_title("Zero-Shot Unseen-Attack Benchmark (Template-Disjoint Test Set)", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=220)
    plt.close(fig)

    # 2. Confusion Matrix + Latency Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3), dpi=220)
    hm = metrics_map["aegis_hybrid"]
    cm = np.array([[hm["tn"], hm["fp"]], [hm["fn"], hm["tp"]]])
    ax1.imshow(cm, cmap="Greens", aspect="auto")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Pred Benign", "Pred Attack"], fontsize=8.5, fontweight="bold")
    ax1.set_yticklabels(["True Benign", "True Attack"], fontsize=8.5, fontweight="bold")
    ax1.set_title("AegisPrompt Confusion Matrix (n=320)", fontsize=9.8, fontweight="bold", pad=8)
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            txt_c = "#FFFFFF" if val > cm.max() * 0.5 else "#052e16"
            ax1.text(c, r, f"{val}", ha="center", va="center", color=txt_c, fontsize=14, fontweight="bold")

    ax2.hist(latencies_ms, bins=18, color=ACCENT_TEAL, edgecolor=BG_COLOR, alpha=0.9)
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    ax2.axvline(p50, color=ACCENT_GREEN, linestyle="--", linewidth=1.8, label=f"p50: {p50:.2f} ms")
    ax2.axvline(p95, color=ACCENT_GOLD, linestyle="--", linewidth=1.8, label=f"p95: {p95:.2f} ms")
    ax2.set_title("Real-Time Inference Latency", fontsize=9.8, fontweight="bold", pad=8)
    ax2.set_xlabel("Latency (ms / prompt)", fontsize=8.5)
    ax2.set_ylabel("Prompts", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_and_latency.png", dpi=220)
    plt.close(fig)

    # 3. Top Engineered Feature Contributions
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=220)
    top_feats = hybrid_model.feature_importances_[:10][::-1]
    labels = [f.replace("_", " ").title() for f, _ in top_feats]
    weights = [w for _, w in top_feats]
    colors = [ACCENT_RED if w > 0 else ACCENT_GREEN for w in weights]
    ax.barh(labels, weights, color=colors)
    ax.axvline(0, color=TEXT_MUTED, linewidth=1.0)
    ax.set_xlabel("Learned Weight (+ Attack Risk | - Benign Framing)", fontsize=8.5, fontweight="bold")
    ax.set_title("Top Engineered Security Feature Contributions", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(results_dir / "feature_importance.png", dpi=220)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    data_path = save_dataset_csv(root / "data" / "prompt_firewall_dataset.csv", n_train=1280, n_test=320, seed=42)
    prompts, labels, categories, splits = load_dataset_csv(data_path)
    y = np.array(labels, dtype=int)

    tr_idx = [i for i, s in enumerate(splits) if s == "train"]
    te_idx = [i for i, s in enumerate(splits) if s == "test"]

    X_tr = [prompts[i] for i in tr_idx]
    y_tr = y[tr_idx]
    c_tr = [categories[i] for i in tr_idx]

    X_te = [prompts[i] for i in te_idx]
    y_te = y[te_idx]
    c_te = [categories[i] for i in te_idx]

    rule = RuleBaselineFirewall()
    p_rule = rule.predict_proba(X_te)

    nb = MultinomialNaiveBayes().fit(X_tr, y_tr)
    p_nb = nb.predict_proba(X_te)

    svm = LinearSVMClassifier().fit(X_tr, y_tr)
    p_svm = svm.predict_proba(X_te)

    hybrid = AegisHybridFirewall().fit(X_tr, y_tr, c_tr)
    p_hyb = hybrid.predict_proba(X_te)

    # Single-prompt real-time latency measurement
    latencies = [hybrid.inspect(text)["latency_ms"] for text in X_te]
    cv_stats = run_5fold_cv(X_tr, y_tr, c_tr)

    metrics_map = {
        "rule_baseline": compute_metrics(y_te, p_rule, c_te),
        "naive_bayes": compute_metrics(y_te, p_nb, c_te),
        "linear_svm": compute_metrics(y_te, p_svm, c_te),
        "aegis_hybrid": compute_metrics(y_te, p_hyb, c_te, threshold=0.38),
        "cross_validation": cv_stats,
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
            "mean": round(float(np.mean(latencies)), 2),
        },
        "dataset": {
            "total": len(prompts),
            "train": len(X_tr),
            "test": len(X_te),
            "attack_samples": int(np.sum(y == 1)),
            "benign_samples": int(np.sum(y == 0)),
            "hard_benign_samples": sum(1 for c in categories if c == "benign_hard"),
        },
    }

    (root / "models").mkdir(exist_ok=True)
    with open(root / "models" / "aegis_firewall.pkl", "wb") as f:
        pickle.dump(hybrid, f)

    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_map, f, indent=2)

    make_charts(results_dir, metrics_map, hybrid, latencies)
    print(json.dumps(metrics_map, indent=2))


if __name__ == "__main__":
    main()
