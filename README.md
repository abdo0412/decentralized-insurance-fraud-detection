# Project 7 — Decentralized Insurance Fraud Detection

A decentralized multi-agent system that audits automobile insurance claims across three modalities — **collision photographs** (*Vision Agent*), **written claim narratives** (*Text Agent*), and **structured policy/claim metadata** (*Tabular Agent*) — before fusing out-of-sample specialist signals inside a cost-sensitive **Decision Agent** (`validate` vs. `audit`).

## Team & Ownership

| Module | Specialist Agent / Scope | Owner |
| :--- | :--- | :--- |
| **Part A** | **Vision Agent** (ResNet50 & 4-Fold EfficientNet-V2-S Transfer Learning, Flip TTA, Grad-CAM) | **Bengriche Abdellah** |
| **Part B** | **Text Agent** (TF-IDF + Multinomial Naive Bayes Baseline & Fine-Tuned DistilBERT) | **Oudjidane Melyssa** |
| **Part C** | **Tabular & Decision Agents** (Leak-Free Claim Linking, Random Forest Meta-Classifier, SHAP & Cost Thresholding) | **Brahmia Islam** |

---

## Decentralized Architecture & Message Contract

```text
                ┌──────────────────────────┐
                │   Incoming Claim Input   │
                │  Photo + Report + Fields │
                └────────────┬─────────────┘
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  Vision Agent   │ │   Text Agent    │ │  Tabular Agent  │
│ ResNet50 + CAM  │ │   DistilBERT    │ │  Random Forest  │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │ JSON              │ JSON              │ JSON
         └───────────────────┼───────────────────┘
                             ▼
                ┌──────────────────────────┐
                │      Decision Agent      │
                │  RF Fusion + Cost Cutoff │
                │   + SHAP / Factor Reason │
                └────────────┬─────────────┘
                             ▼
                  [ VALIDATE  |  AUDIT ]
```

Every specialist agent is self-contained and communicates exclusively via the standardized `AgentMessage` JSON envelope (`agents/base.py`):

```json
{
  "claim_id": "C-0412",
  "agent": "vision | text | tabular | decision",
  "output": {},
  "confidence": 0.92,
  "model_version": "resnet50-v1"
}
```

---

## Repository Structure

```text
decentralized-insurance-fraud-detection/
├── README.md
├── requirements.txt
├── agents/
│   ├── base.py                         # Shared AgentMessage schema & severity-mismatch math
│   ├── vision_agent.py                 # Part A: ResNet50 / EfficientNet-V2-S + Flip TTA + Grad-CAM
│   ├── text_agent.py                   # Part B: Fine-tuned DistilBERT + attention explainability
│   ├── tabular_agent.py                # Part C: Structured-claim Random Forest pipeline
│   └── decision_agent.py               # Part C: Meta-classifier + cost-optimal threshold + SHAP
├── orchestrator/
│   └── coordinator.py                  # Concurrent multi-agent dispatcher (ThreadPoolExecutor)
├── explain/
│   └── gradcam.py                      # Part A: Single-model & ensemble Grad-CAM overlays
├── app/
│   ├── streamlit_app.py                # Interactive multi-agent audit dashboard
│   └── demo_assets/                    # Held-out collision photos for 3 canonical demo claims
├── models/
│   ├── tabular_agent.joblib            # Trained Part C TabularAgent (tracked in Git)
│   ├── decision_agent.joblib           # Trained Part C DecisionAgent (tracked in Git)
│   ├── vision_resnet50_v1.pt           # Part A Champion CNN checkpoint (~90 MB, via Google Drive)
│   └── distilbert_insurance_fraud/     # Part B Fine-tuned DistilBERT (~255 MB, via Google Drive)
├── notebooks/
│   ├── 01_vision_cnn_training.ipynb    # Part A GPU training & evaluation notebook
│   └── text/
│       ├── 01_dataset_analysis_preparation.ipynb
│       ├── 02_text_transformation.ipynb
│       ├── 03_data_splitting.ipynb
│       ├── 04_tfidf_naive_bayes.ipynb
│       ├── 05_distilbert.ipynb
│       └── 06_generate_text_predictions.ipynb
├── scripts/
│   ├── prepare_vision_data.py          # Part A: Stratified leak-free split (70% CNN / 30% Held-out)
│   ├── train_vision_cnn.py             # Part A: Two-stage CNN transfer learning & evaluation
│   ├── predict_held_out.py             # Part A: Batch inference on held-out / linked claims
│   ├── prepare_claim_data.py           # Part C: Clean & split structured insurance claims
│   ├── build_vision_photo_pool_manifest.py
│   ├── link_claims_to_photos.py        # Part C: Leak-free attachment of held-out photos to claims
│   ├── train_tabular_agent.py          # Part C: Fit & evaluate TabularAgent
│   ├── prepare_decision_agent_data.py  # Part C: Assemble OOF specialist predictions + mismatch features
│   └── train_decision_agent.py         # Part C: Fit DecisionAgent & calibrate FN/FP cost threshold
├── report/
│   ├── final_report.pdf                # Compiled 17-page English LaTeX technical report
│   ├── latex_overleaf_source.zip       # One-click Overleaf LaTeX source bundle
│   ├── latex/                          # Modular LaTeX source (main.tex + sections/01..05)
│   ├── part_a_vision_section.md        # Standalone Part A markdown write-up
│   └── figures/                        # 300-DPI confusion matrices, Grad-CAM, ROC/PR & ablation plots
├── presentation/
│   ├── fraud_detection_10min.pptx      # 10-slide widescreen PowerPoint deck with speaker notes
│   ├── speaker_notes_10min.md          # Minute-by-minute 10-min defense script (Abdellah, Melyssa, Islam)
│   └── felo_slides_links.md            # Online Felo Slides & LiveDoc presentation URLs
└── tests/
    ├── test_vision_agent.py            # Part A contract & Grad-CAM tests
    ├── test_text_agent.py              # Part B contract, threshold & explainability tests
    └── test_end_to_end_pipeline.py     # Part C & full ClaimCoordinator integration tests
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Model Checkpoints
- **Included in repository:** `models/tabular_agent.joblib` (4.1 MB) and `models/decision_agent.joblib` (5.4 MB).
- **Large deep-learning checkpoints (hosted on Google Drive due to GitHub's 100 MB file-size limit):** Download and place inside `models/`:
  - **Part A — Vision CNN (`vision_resnet50_v1.pt` / `vision_efficientnet_v2_s.pt`):** [Google Drive — Part A Checkpoints](https://drive.google.com/drive/folders/1egmU2UvX46DgGKTiMwypbHIhUw6-zlfM?usp=sharing)
  - **Part B — Text DistilBERT (`distilbert_insurance_fraud_adapted/` & Phase-1 checkpoint):** [Google Drive — Part B Checkpoints](https://drive.google.com/drive/folders/1ujxDfZWEDiFRclUGaW810RuTNUSZTaNw?usp=sharing)
- *Note:* All agents implement deterministic fallbacks so `pytest` and the Streamlit dashboard remain runnable even before downloading the large neural weights.

### 3. Launch the Interactive Streamlit Demo
```bash
streamlit run app/streamlit_app.py
```
Explore the three pre-configured audit scenarios (**Clearly Honest**, **Clearly Fraudulent**, **Borderline**) or upload a custom collision photo, adjust claim metadata, and inspect Grad-CAM heatmaps, token cues, SHAP/feature attributions, and the cost-sensitive audit threshold in real time.

### 4. Run the Automated Test Suite
```bash
pytest -q
```

---

## Reproducing Training Pipelines

### Part A — Vision Agent
```bash
# 1. Leak-free two-pool split (70% CNN dev pool vs. 30% held-out claims pool)
python scripts/prepare_vision_data.py \
  --raw-dir data/raw/vehicle_damage \
  --output-dir data/processed

# 2. Two-stage transfer learning & test evaluation
python scripts/train_vision_cnn.py \
  --splits-dir data/processed/cnn_splits \
  --backbone resnet50 \
  --epochs-warmup 5 \
  --epochs-finetune 12

# 3. Export held-out photo predictions for Part C
python scripts/predict_held_out.py \
  --claims-csv data/processed/held_out_images.csv \
  --weights models/vision_resnet50_v1.pt \
  --output-csv data/processed/vision_predictions.csv
```

### Part B — Text Agent
Run `notebooks/text/01_dataset_analysis_preparation.ipynb` through `06_generate_text_predictions.ipynb` sequentially to reproduce preprocessing, TF-IDF + Multinomial Naive Bayes baseline evaluation, DistilBERT fine-tuning (`max_length=128`, validation-tuned threshold `0.46`), and out-of-sample narrative scoring.

### Part C — Tabular & Decision Agents
```bash
# 1. Prepare structured claim splits & link held-out photos without leakage
python scripts/prepare_claim_data.py
python scripts/build_vision_photo_pool_manifest.py
python scripts/link_claims_to_photos.py

# 2. Train TabularAgent, assemble specialist OOF features, and train DecisionAgent
python scripts/train_tabular_agent.py
python scripts/prepare_decision_agent_data.py
python scripts/train_decision_agent.py
```
