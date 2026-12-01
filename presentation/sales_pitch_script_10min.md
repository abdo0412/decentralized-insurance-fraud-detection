# ClaimShield AI — 10-Minute Executive Sales Pitch Script & Q&A Sheet

**Audience:** VP of Claims / Chief Risk Officer / Insurance CTO (Prof. Sid Ahmed Boudaoud)  
**Co-Founders:** **Bengriche Abdellah** (CEO & Vision AI) · **Oudjidane Melyssa** (Head of NLP) · **Brahmia Islam** (Head of Risk, Decision & Platform)  
**Product Positioning:** *ClaimShield AI* — Drop-in, decentralized multimodal claims triage engine that auto-fast-tracks honest policyholders while flagging costly fraud with courtroom-ready proof.

---

## 10-Minute Pitch Run-of-Show

| Slide | Clock | Speaker | Key Sales Message (Speak Business Value, Not Hyperparameters) |
| :---: | :---: | :--- | :--- |
| **1** | `0:00–0:45` | **Abdellah** | **Hook:** Auto insurers lose 5–10% of payouts to fraud while slow manual audits drive honest customers to competitors. Meet **ClaimShield AI**: instant, 100% explainable multimodal claims triage. |
| **2** | `0:45–1:45` | **Abdellah** | **The \$ Bleed:** Fraud hides in the gaps between teams. A claimant files a **\$38,500 Total Loss**, uploads a **minor bumper scratch**, and writes an evasive report — today, siloed checks miss it or bottleneck 100% of honest claims. |
| **3** | `1:45–2:45` | **Abdellah** | **Why Decentralized = CTO's Dream:** Three independent AI specialists (Photo, Narrative, Policy Risk) communicate via clean JSON APIs. **Zero single point of failure**: claims arrive piecemeal without stalling, runs **100% on-premise** (zero external data leaks), and lets you upgrade one module without touching the rest. |
| **4** | `2:45–3:45` | **Abdellah** | **Capability 1 — Visual Damage Verification:** Automatically verifies collision photos against declared severity with **0% extreme false positives (`0/56` minor scratches mislabeled as severe)** and hands adjusters a **Grad-CAM visual highlight** showing exact physical damage. |
| **5** | `3:45–4:45` | **Melyssa** | **Capability 2 — Statement Intelligence:** Screens written statements automatically (`81.3%` accuracy on adapted claims), highlights red-flag phrases (*"no witnesses"*, *"no police"*, *"urgent wire"*), and **adapts rapidly** to any insurer's claim templates (proven: `0.18 -> 0.65` F1 after onboarding adaptation; easy swap to French/Arabic CamemBERT/AraBERT). |
| **6** | `4:45–6:00` | **Islam** | **Capability 3 — The CRO Cost-Control Knob (Killer Slide):** Instead of an arbitrary `0.50` AI cutoff, your Risk team dials your real business cost ratio (**5:1** missed fraud vs. desk review). Result: **89.2% of fraudulent claims caught (33/37)** while **~70% of honest claims auto-validate** with zero human touch. |
| **7** | `6:00–6:45` | **Islam** | **Audit-Ready Explainability & Compliance:** Adjusters never receive a black-box score. Every alert ships with **Grad-CAM visual proof + highlighted text signals + per-claim TreeSHAP drivers + deterministic plain-English reason** (zero LLM hallucinations) + one-line compliance guardrails to blacklist protected attributes. |
| **8** | `6:45–8:15` | **Live Demo** | **90-Second Product Walkthrough (`streamlit run app/streamlit_app.py`):** Show (1) *Clearly Honest* auto-validated instantly, (2) *Clearly Fraudulent* (\$38.5k Total Loss vs. bumper scratch) flagged with Grad-CAM + TreeSHAP, (3) live **Cost Threshold Slider** adjusting audit sensitivity in real time. |
| **9** | `8:15–9:15` | **Abdellah / Islam** | **Low-Risk 30-Day Shadow-Mode Pilot & ROI:** Transparent about public/linked PoC data. **Zero-risk onboarding:** run silently alongside existing adjusters for 30 days on real claims, calibrate to your real loss ratios, then go live with per-claim API or on-premise Docker pricing. |
| **10** | `9:15–10:00` | **All** | **The Ask:** **89.2% fraud captured · ~70% honest claims fast-tracked · 100% on-premise & explainable.** Ready for your questions! |

---

## Rapid-Fire Executive Q&A Cheat Sheet

1. **False alarms annoying honest customers (~30% FP at 5:1)?** Flagged $\neq$ rejected. It enters a prioritized adjuster queue with pre-highlighted proof, while 70% of honest claims clear instantly. Tighter SIU staffing? Dial the knob to `3:1` (FP drops 34 $\to$ 20, still 81% fraud recall).
2. **Synthetic photo linking / generated narratives?** Owned transparently: we stripped synthetic leakage to keep metrics scientifically honest. Real multi-angle insurer photos & authentic adjuster notes carry *more* independent fraud signal, validated during our 30-day Shadow-Mode Pilot.
3. **Data privacy / GDPR?** 100% local/on-premise execution — zero customer photos or PII ever leave your VPC to external LLM APIs.
4. **French / Arabic claims (local market)?** Decoupled Text Agent behind JSON contract — swap in CamemBERT / AraBERT / XLM-RoBERTa without touching Vision, Tabular, or Decision engines.
5. **Adversarial fraudsters (reused / stock photos)?** Multimodal fusion forces fraudsters to beat 3 independent agents; modular Vision pipeline cleanly accepts EXIF timestamp + perceptual-hash duplicate checks.
6. **Regulatory bias (ZIP / hobbies in Kaggle dataset)?** Explicit `_EXCLUDED_FEATURE_PARTS` guardrail blacklists protected/proxy attributes in one config line prior to production compliance sign-off.
