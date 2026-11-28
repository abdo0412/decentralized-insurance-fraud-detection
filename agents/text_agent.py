
"""
Part B: Text Agent
TF-IDF + Naive Bayes baseline, DistilBERT final model.

Owner: Person B.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from agents.base import AgentMessage, BaseAgent


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "distilbert_insurance_fraud"
)

FINAL_THRESHOLD = 0.46
MAX_LENGTH = 128

SUSPICIOUS_CUES: List[str] = [
    "urgent",
    "immediately",
    "cash",
    "no witnesses",
    "no police",
    "somewhere",
    "dark road",
    "totaled",
    "wire transfer",
    "asap",
    "cannot remember",
]


class TextAgent(BaseAgent):
    """Analyzes claim narratives and returns a fraud suspicion score."""

    agent_name = "text"
    model_version = "distilbert-insurance-fraud-v1"

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = None
        self.model = None

        if not MODEL_PATH.exists():
            print(f"Model directory not found: {MODEL_PATH}")
            print("Using keyword fallback.")
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(MODEL_PATH)
            )

            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(MODEL_PATH)
            )

            if self.model.config.num_labels != 2:
                raise ValueError(
                    "Expected a binary classification model."
                )

            self.model.to(self.device)
            self.model.eval()

            print("DistilBERT loaded successfully.")
            print(f"Device: {self.device}")

        except Exception as error:
            self.tokenizer = None
            self.model = None

            print(f"Error loading DistilBERT: {error}")
            print("Using keyword fallback.")

    def _heuristic_fallback(
        self,
        claim_id: str,
        narrative: str
    ) -> AgentMessage:

        text_lower = str(narrative).lower()

        triggered = [
            cue for cue in SUSPICIOUS_CUES
            if cue in text_lower
        ]

        base_score = 0.18 + 0.18 * len(triggered)

        suspicion_score = round(
            min(0.95, max(0.05, base_score)), 4
        )

        confidence = max(
            suspicion_score,
            1.0 - suspicion_score
        )

        return AgentMessage(
            claim_id=str(claim_id),
            agent=self.agent_name,
            output={
                "suspicion_score": suspicion_score,
                "label": (
                    "suspicious"
                    if suspicion_score >= FINAL_THRESHOLD
                    else "normal"
                ),
                "top_tokens": triggered[:5],
            },
            confidence=round(confidence, 4),
            model_version="keyword-fallback-v1",
        )

    def predict(
        self,
        claim_id: str,
        narrative: str = "",
        **kwargs: Any
    ) -> AgentMessage:

        if self.model is None or self.tokenizer is None:
            return self._heuristic_fallback(
                claim_id,
                narrative
            )

        inputs = self.tokenizer(
            str(narrative),
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]

        # Class 0 = Legitimate, Class 1 = Fraud
        suspicion_score = float(probabilities[1].item())

        label = (
            "suspicious"
            if suspicion_score >= FINAL_THRESHOLD
            else "normal"
        )

        confidence = (
            suspicion_score
            if label == "suspicious"
            else 1.0 - suspicion_score
        )

        return AgentMessage(
            claim_id=str(claim_id),
            agent=self.agent_name,
            output={
                "suspicion_score": round(suspicion_score, 4),
                "label": label,
                "top_tokens": [],
            },
            confidence=round(confidence, 4),
            model_version=self.model_version,
        )
