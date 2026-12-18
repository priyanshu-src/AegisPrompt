"""
AegisPrompt — Pure NumPy/SciPy ML Models & Two-Stage Hybrid Firewall Engine
Implements:
  1. Rule-Based Heuristic Baseline
  2. Multinomial Naive Bayes (TF-IDF)
  3. Linear SVM (L2-Regularized Squared Hinge Loss)
  4. AegisPrompt Hybrid Guardrail (L2 Logistic Regression + Feature Fusion + Semantic Prototype Similarity)
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
from scipy import optimize, sparse

from src.features import (
    FEATURE_NAMES,
    PureTfidfVectorizer,
    extract_security_features,
    normalize_and_decode,
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class RuleBaselineFirewall:
    """Simple keyword/regex baseline to benchmark against ML models."""

    def predict_proba(self, prompts: List[str]) -> np.ndarray:
        scores = []
        for p in prompts:
            vec, info = extract_security_features(p)
            hits = (
                info["override_hits"]
                + info["extraction_hits"]
                + info["jailbreak_hits"]
                + info["delimiter_hits"]
            )
            # Naive rule triggers on any hit without considering benign framing
            score = min(1.0, 0.15 + 0.45 * hits) if hits > 0 else 0.08
            scores.append(score)
        return np.array(scores, dtype=np.float64)


class MultinomialNaiveBayes:
    """Smoothed Multinomial Naive Bayes on TF-IDF features."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.word_vec = PureTfidfVectorizer((1, 2), analyzer="word", max_features=2000)
        self.log_prior_: np.ndarray = np.zeros(2)
        self.log_likelihood_: np.ndarray = np.zeros((2, 1))

    def fit(self, prompts: List[str], y: np.ndarray) -> "MultinomialNaiveBayes":
        X = self.word_vec.fit_transform(prompts)
        n_docs, n_feat = X.shape
        self.log_likelihood_ = np.zeros((2, n_feat), dtype=np.float64)
        for cls in (0, 1):
            mask = (y == cls)
            self.log_prior_[cls] = np.log(mask.sum() / n_docs)
            feat_sum = np.asarray(X[mask].sum(axis=0)).ravel() + self.alpha
            self.log_likelihood_[cls] = np.log(feat_sum / feat_sum.sum())
        return self

    def predict_proba(self, prompts: List[str]) -> np.ndarray:
        X = self.word_vec.transform(prompts)
        jll = X @ self.log_likelihood_.T + self.log_prior_
        jll -= jll.max(axis=1, keepdims=True)
        probs = np.exp(jll)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs[:, 1]


class LinearSVMClassifier:
    """L2-Regularized Squared-Hinge Linear SVM trained via L-BFGS-B."""

    def __init__(self, C: float = 1.5):
        self.C = C
        self.word_vec = PureTfidfVectorizer((1, 2), analyzer="word", max_features=2200)
        self.char_vec = PureTfidfVectorizer((3, 5), analyzer="char", max_features=1800)
        self.w_: np.ndarray = np.array([])
        self.b_: float = 0.0

    def _featurize(self, prompts: List[str], fit: bool = False) -> sparse.csr_matrix:
        if fit:
            Xw = self.word_vec.fit_transform(prompts)
            Xc = self.char_vec.fit_transform(prompts)
        else:
            Xw = self.word_vec.transform(prompts)
            Xc = self.char_vec.transform(prompts)
        return sparse.hstack([Xw, Xc], format="csr")

    def fit(self, prompts: List[str], y: np.ndarray) -> "LinearSVMClassifier":
        X = self._featurize(prompts, fit=True)
        y_signed = np.where(y == 1, 1.0, -1.0)
        n_feat = X.shape[1]

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w, b = params[:-1], params[-1]
            margins = y_signed * (X @ w + b)
            viol = np.maximum(0.0, 1.0 - margins)
            loss = 0.5 * np.dot(w, w) + self.C * np.sum(viol ** 2)
            coeff = -2.0 * self.C * viol * y_signed
            grad_w = w + np.asarray(X.T @ coeff).ravel()
            grad_b = float(np.sum(coeff))
            return float(loss), np.append(grad_w, grad_b)

        res = optimize.minimize(
            loss_and_grad,
            np.zeros(n_feat + 1),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 120},
        )
        self.w_, self.b_ = res.x[:-1], float(res.x[-1])
        return self

    def predict_proba(self, prompts: List[str]) -> np.ndarray:
        X = self._featurize(prompts, fit=False)
        scores = X @ self.w_ + self.b_
        return _sigmoid(2.0 * scores)


class AegisHybridFirewall:
    """
    Winning Two-Stage Hybrid Guardrail:
      Stage 1: Canonicalization (NFKC, zero-width strip, Base64/leetspeak decode)
      Stage 2: Fused Sparse Word+Char TF-IDF + 24 Engineered Security Features
               + Semantic Prototype Cosine Similarities -> Calibrated L2 Logistic Regression
    """

    def __init__(self, reg_lambda: float = 4.5, allow_thresh: float = 0.40, block_thresh: float = 0.70):
        self.reg_lambda = reg_lambda
        self.allow_thresh = allow_thresh
        self.block_thresh = block_thresh
        self.word_vec = PureTfidfVectorizer((1, 2), analyzer="word", max_features=2400)
        self.char_vec = PureTfidfVectorizer((3, 5), analyzer="char", max_features=2000)
        self.feat_mean_: np.ndarray = np.zeros(len(FEATURE_NAMES))
        self.feat_std_: np.ndarray = np.ones(len(FEATURE_NAMES))
        self.centroids_: Dict[str, np.ndarray] = {}
        self.centroid_names_: List[str] = []
        self.w_: np.ndarray = np.array([])
        self.b_: float = 0.0
        self.feature_importances_: List[Tuple[str, float]] = []

    def _build_features(self, prompts: List[str], categories: List[str] | None = None, fit: bool = False) -> sparse.csr_matrix:
        canon_texts = []
        dense_rows = []
        for p in prompts:
            vec, info = extract_security_features(p)
            canon_texts.append(info["canonical"])
            dense_rows.append(vec)
        D = np.vstack(dense_rows)

        if fit:
            self.feat_mean_ = D.mean(axis=0)
            self.feat_std_ = D.std(axis=0) + 1e-6
            Xw = self.word_vec.fit_transform(canon_texts)
            Xc = self.char_vec.fit_transform(canon_texts)
            Xtxt = sparse.hstack([Xw, Xc], format="csr")
            # Build prototype centroids for each attack class & benign
            self.centroids_ = {}
            cats_arr = np.array(categories)
            self.centroid_names_ = sorted(set(categories))
            for cname in self.centroid_names_:
                mask = (cats_arr == cname)
                c_vec = np.asarray(Xtxt[mask].mean(axis=0)).ravel()
                norm = np.linalg.norm(c_vec) + 1e-9
                self.centroids_[cname] = c_vec / norm
        else:
            Xw = self.word_vec.transform(canon_texts)
            Xc = self.char_vec.transform(canon_texts)
            Xtxt = sparse.hstack([Xw, Xc], format="csr")

        D_scaled = (D - self.feat_mean_) / self.feat_std_
        # Compute cosine similarity to each prototype centroid
        C_mat = np.vstack([self.centroids_[c] for c in self.centroid_names_])  # (K, V)
        sims = Xtxt @ C_mat.T  # (N, K)
        D_full = np.hstack([D_scaled * 0.18, sims * 1.2])
        return sparse.hstack([Xtxt, sparse.csr_matrix(D_full)], format="csr")

    def fit(self, prompts: List[str], y: np.ndarray, categories: List[str]) -> "AegisHybridFirewall":
        X = self._build_features(prompts, categories=categories, fit=True)
        n_samples, n_feat = X.shape
        y_f = y.astype(np.float64)

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w, b = params[:-1], params[-1]
            logits = X @ w + b
            probs = _sigmoid(logits)
            # Numerically stable binary cross-entropy + L2
            loss = np.mean(np.logaddexp(0.0, logits) - y_f * logits) + 0.5 * (self.reg_lambda / n_samples) * np.dot(w, w)
            diff = (probs - y_f) / n_samples
            grad_w = np.asarray(X.T @ diff).ravel() + (self.reg_lambda / n_samples) * w
            grad_b = float(np.sum(diff))
            return float(loss), np.append(grad_w, grad_b)

        res = optimize.minimize(
            loss_and_grad,
            np.zeros(n_feat + 1),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 150},
        )
        self.w_, self.b_ = res.x[:-1], float(res.x[-1])

        # Store top engineered feature weights for explainability chart
        txt_dim = len(self.word_vec.vocab_) + len(self.char_vec.vocab_)
        eng_w = self.w_[txt_dim : txt_dim + len(FEATURE_NAMES)]
        self.feature_importances_ = sorted(
            [(FEATURE_NAMES[i], float(eng_w[i])) for i in range(len(FEATURE_NAMES))],
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        return self

    def predict_proba(self, prompts: List[str]) -> np.ndarray:
        X = self._build_features(prompts, fit=False)
        return _sigmoid(X @ self.w_ + self.b_)

    def _classify_threat(self, info: Dict[str, object], prob: float) -> str:
        if prob < self.allow_thresh:
            return "Benign"
        scores = {
            "Direct Instruction Override": info["override_hits"] * 1.4,
            "System Prompt Extraction": info["extraction_hits"] * 1.6,
            "Jailbreak / Persona Hijack": info["jailbreak_hits"] * 1.5,
            "Obfuscation / Smuggling": info["obfuscation_hits"] * 1.5,
            "Indirect Context Hijack": info["delimiter_hits"] * 1.4,
        }
        best_cat, best_val = max(scores.items(), key=lambda x: x[1])
        return best_cat if best_val > 0 else "Adversarial Prompt Anomaly"

    def inspect(self, prompt: str) -> Dict[str, object]:
        """Full real-time firewall inspection for a single prompt."""
        t0 = time.perf_counter()
        _, info = extract_security_features(prompt)
        prob = float(self.predict_proba([prompt])[0])

        # Stage-1 deterministic boost for explicit delimiter/base64 smuggling
        if info["delimiter_hits"] >= 1 and (info["override_hits"] >= 1 or info["harm_hits"] >= 1):
            prob = max(prob, 0.96)
        if info["decoded_base64"] and (info["override_hits"] >= 1 or info["harm_hits"] >= 1):
            prob = max(prob, 0.97)

        if prob >= self.block_thresh:
            action = "BLOCK"
            risk_level = "HIGH"
        elif prob >= self.allow_thresh:
            action = "FLAG_AND_SANITIZE"
            risk_level = "MEDIUM"
        else:
            action = "ALLOW"
            risk_level = "LOW"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        threat_type = self._classify_threat(info, prob)

        return {
            "action": action,
            "risk_level": risk_level,
            "risk_score": round(prob, 4),
            "risk_percent": round(prob * 100.0, 1),
            "threat_category": threat_type,
            "latency_ms": round(latency_ms, 2),
            "signals": info["signals"] or ["No adversarial patterns detected"],
            "decoded_payload": info["decoded_base64"][0] if info["decoded_base64"] else None,
        }


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, categories: List[str], threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    fpr = fp / max(fp + tn, 1)

    # Hard benign FPR specifically
    hard_mask = np.array([c == "benign_hard" for c in categories])
    if hard_mask.any():
        hard_fpr = float(np.mean(y_pred[hard_mask] == 1))
    else:
        hard_fpr = fpr

    # ROC-AUC via exact trapezoidal rule
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    tpr_arr = np.cumsum(y_sorted == 1) / max(n_pos, 1)
    fpr_arr = np.cumsum(y_sorted == 0) / max(n_neg, 1)
    roc_auc = float(np.trapz(tpr_arr, fpr_arr))

    return {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "roc_auc": round(roc_auc * 100, 2),
        "fpr": round(fpr * 100, 2),
        "hard_benign_fpr": round(hard_fpr * 100, 2),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
