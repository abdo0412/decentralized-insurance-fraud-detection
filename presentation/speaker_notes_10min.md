# 10-Minute Presentation Script & Speaker Timing — Project 7

**Total Duration:** `10:00` (10 Slides + 60-second Streamlit Live Walkthrough)  
**Team:** Bengriche Abdellah (Part A) · Oudjidane Melyssa (Part B) · Brahmia Islam (Part C)

---

## Timing Breakdown

| Slide | Clock | Speaker | Key Talking Points |
| :---: | :---: | :--- | :--- |
| **1** | `0:00–0:40` | **Abdellah** | Introduce *Decentralized Automobile Insurance Fraud Detection* and how we split the system into three independent specialist agents (Vision, Text, Tabular/Decision). |
| **2** | `0:40–1:40` | **Abdellah** | **The Problem:** Fraud appears as *cross-modal inconsistency* (e.g., claiming a \$38.5k *Total Loss* with a photo of a minor scratch and an evasive report). Monolithic models fail when modalities are missing and give zero human-verifiable explanation. |
| **3** | `1:40–2:40` | **Abdellah** | **Architecture:** Show `ClaimCoordinator` running all three agents in parallel (`ThreadPoolExecutor`), sharing zero internal weights—only the 5-field `AgentMessage` JSON envelope and continuous severity mismatch $\Delta_{\text{cont}} = r_{\text{declared}} - \mathbb{E}[r_{\text{photo}}]$. |
| **4** | `2:40–4:00` | **Abdellah** | **Part A (Vision):** 70/30 leak-free image split (`490` held-out photos never seen by CNN). Two-stage ResNet50 (`71.51%` Test Acc, `0.7115` Macro F1) vs. 4-Fold EfficientNet-V2-S (`69.39%` CV F1). Highlight **0 / 56 (`0%`) minor $\to$ severe errors** and **Grad-CAM** focusing directly on physical dents/crush zones. |
| **5** | `4:00–5:15` | **Melyssa** | **Part B (Text Benchmark):** `30,000` claims with `88.53% vs. 11.47%` class imbalance. Show why TF-IDF + Naive Bayes collapsed without SMOTE (`F1 = 0`), how train-only SMOTE lifted recall to `76.7%` (`\alpha=5`), and how fine-tuned **DistilBERT** beat NB+SMOTE on all 5 test metrics (`+41%` relative F1, `0.712` ROC-AUC). |
| **6** | `5:15–6:15` | **Melyssa** | **Part B (Domain Adaptation):** Direct transfer onto Part C's 42-column claims suffered domain shift (`0.18` F1). Sequential 4-epoch fine-tuning from `checkpoint-1313` lifted validation **F1 to `0.650`, Accuracy to `81.3%`, and ROC-AUC to `0.7792`** (`t = 0.46`). |
| **7** | `6:15–7:30` | **Islam** | **Part C (Leakage Firewall & Tabular RF):** Explain the 5 anti-leakage rules—frozen 150-claim test split, shared 5 folds, and **label-independent disjoint photo linking** (fixing synthetic target leakage). 300-tree Tabular RF (`0.6443` PR-AUC) + 500-tree Decision RF (`0.6565` 5-fold CV PR-AUC). |
| **8** | `7:30–8:30` | **Islam** | **Part C (5:1 Cost Policy & Ablation):** Tuning the cutoff for `5:1` FN:FP cost (`t* = 0.13`) catches **33 / 37 validation frauds (`89.19%` recall, only 4 missed)**. Ablation proves combining all 3 specialist agents lifts `F1@0.50` to `0.6905` and beats Logistic Regression by `+0.0826` PR-AUC. |
| **9** | `8:30–9:30` | **All / Demo** | **Streamlit Live Walkthrough:** Show *Clearly Honest* (`VALIDATE`), *Clearly Fraudulent* (`AUDIT` with `Δ = +2.0` scratch vs. Total Loss, Grad-CAM, suspicious tokens, and TreeSHAP table), and *Borderline* with the live threshold slider. |
| **10** | `9:30–10:00` | **All** | **Conclusion:** Recap end-to-end metrics, transparently note synthetic pairing/narrative limitations, and open for Q&A. |
