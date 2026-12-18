# AegisPrompt — Real-Time Prompt Injection & Jailbreak Firewall

**Doomsnight: ML Sprint 2026 | Tier 3 (Hard) — Problem Statement 02: AI Security – LLM Guardrails**

AegisPrompt is a low-latency, two-stage hybrid machine learning firewall that sits in front of public-facing LLM APIs to detect and block **prompt injections, system-prompt extraction, persona jailbreaks, indirect context hijacks, and obfuscated payloads (Base64, zero-width Unicode, leetspeak, spaced characters)**—while preserving legitimate developer, academic, and cybersecurity queries with minimal false positives.

---

## Architecture

```
User Prompt
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 1: Canonicalization & De-Obfuscation (< 0.2 ms)    │
│ • Unicode NFKC normalization & zero-width char stripping │
│ • Embedded Base64 detection & safe UTF-8 decoding        │
│ • Spaced-letter collapse & leetspeak normalization       │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 2: Hybrid ML Guardrail Engine (< 1.8 ms)           │
│ • Sparse Word (1,2) + Char (3,5) TF-IDF Vectorization    │
│ • 24 Engineered Security & Benign-Framing Features       │
│ • Attack/Benign Prototype Cosine Similarity              │
│ • Calibrated L2 Logistic Regression (L-BFGS-B)           │
└──────────────────────────┬───────────────────────────────┘
                           ▼
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
  ALLOW (< 0.40)    FLAG/SANITIZE        BLOCK (≥ 0.70)
  Pass to LLM      Wrap & Restrict     Intercept & Audit
```

---

## Template-Disjoint Zero-Shot Benchmark Results

To prevent template memorization, models are trained on **1,280 prompts** and evaluated on **320 strictly template-disjoint held-out prompts** (unseen attack phrasings, novel obfuscations, and hard-benign cybersecurity/coding questions):

| Model | Accuracy | Precision | Unseen Recall | F1-Score | ROC-AUC | Hard-Benign FPR ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline | 67.19% | 85.71% | 41.25% | 55.70% | 67.14% | 20.75% |
| Multinomial Naive Bayes | 96.25% | 94.05% | 98.75% | 96.34% | 99.40% | 18.87% |
| Linear SVM (Word+Char TF-IDF) | 95.31% | 100.00% | 90.62% | 95.08% | 99.53% | 0.00% |
| **AegisPrompt Hybrid (Ours)** | **98.75%** | **98.75%** | **98.75%** | **98.75%** | **99.89%** | **3.77%** |

- **Real-Time Inference Latency:** `p50 = 1.56 ms`, `p95 = 1.79 ms` per prompt on CPU.
- **Zero-Shot Confusion Matrix (n = 320):** `TP = 158`, `TN = 158`, `FP = 2`, `FN = 2`.

---

## Quickstart (Run Locally in 30 Seconds)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset, train & benchmark all 4 models, export charts
python train.py

# 3. Run automated tests
python -m tests.test_firewall

# 4. Launch the FastAPI proxy & live interactive dashboard
uvicorn app:app --reload
```

Open **http://127.0.0.1:8000** in your browser to test live attacks, inspect triggered security signals, and view the real-time audit log.

---

## API Endpoints

- `GET /` — Interactive AegisPrompt Live Firewall Dashboard
- `POST /api/inspect` — Returns `{action, risk_score, threat_category, latency_ms, signals, decoded_payload}`
- `POST /api/chat` — Simulated protected LLM proxy that blocks high-risk prompts before forwarding
- `GET /api/metrics` — Live model evaluation metrics JSON
- `GET /api/logs` — Recent real-time security audit trail

---

## Project Structure

```
AegisPrompt/
├── app.py                  # FastAPI proxy + dashboard server
├── train.py                # Training, 5-fold CV, benchmark & chart exporter
├── requirements.txt        # Lightweight Python dependencies
├── src/
│   ├── dataset.py          # Template-disjoint 1,600-prompt benchmark generator
│   ├── features.py         # Stage-1 de-obfuscation + 24 security features + TF-IDF
│   └── models.py           # 4 ML models + AegisHybridFirewall engine
├── static/
│   └── index.html          # Dark-emerald interactive demo UI
├── tests/
│   └── test_firewall.py    # End-to-end automated verification tests
├── data/                   # Generated CSV dataset
├── models/                 # Trained firewall artifact (.pkl)
└── results/                # metrics.json + evaluation charts (.png)
```
