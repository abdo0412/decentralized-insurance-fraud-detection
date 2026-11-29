"""Part B: Text Agent (TF-IDF + Naive Bayes baseline, DistilBERT final model).

Owner: Person B (Oudjidane Melyssa).
Scores how suspicious a written claim narrative is in [0, 1] using a fine-tuned
DistilBERT sequence classifier, with a deterministic keyword-heuristic fallback
when the fine-tuned checkpoint directory is not present locally.
"""

from __future__ import annotations

from collections import defaultdict
import logging
from pathlib import Path
from typing import Any, Dict, List

from agents.base import AgentMessage, BaseAgent

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADAPTED_MODEL_PATH = PROJECT_ROOT / "models" / "distilbert_insurance_fraud_adapted"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "distilbert_insurance_fraud"


def resolve_default_text_model_path() -> Path:
    """Prefer Phase-2 adapted DistilBERT checkpoint when present, else Phase-1 path."""
    if ADAPTED_MODEL_PATH.exists():
        return ADAPTED_MODEL_PATH
    return DEFAULT_MODEL_PATH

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
    "total loss",
    "wire transfer",
    "asap",
    "cannot remember",
]


class TextAgent(BaseAgent):
    """Specialist Text Agent using fine-tuned DistilBERT (with keyword fallback)."""

    agent_name = "text"
    model_version = "distilbert-insurance-fraud-v1"

    THRESHOLD = FINAL_THRESHOLD
    MAX_LENGTH = MAX_LENGTH

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "auto",
        threshold: float | None = None,
        allow_fallback: bool = True,
    ) -> None:
        self.model_path = (
            Path(model_path) if model_path is not None else resolve_default_text_model_path()
        )
        self.threshold = self.THRESHOLD if threshold is None else float(threshold)
        self.allow_fallback = allow_fallback
        self.tokenizer = None
        self.model = None
        self.device = None
        self.using_fallback = False

        if not self.model_path.exists():
            if not self.allow_fallback:
                raise FileNotFoundError(
                    f"DistilBERT model directory not found at {self.model_path}. "
                    "Place `distilbert_insurance_fraud/` inside `models/` (see README.md)."
                )
            logger.warning(
                "DistilBERT checkpoint not found at %s; using keyword fallback.",
                self.model_path,
            )
            self._enable_fallback()
            return

        self._load_distilbert(device=device)

    def _enable_fallback(self) -> None:
        self.using_fallback = True
        self.model_version = "keyword-fallback-v1"

    def _load_distilbert(self, device: str = "auto") -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if device == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)

            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
            try:
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_path),
                    attn_implementation="eager",
                )
            except TypeError:
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_path)
                )

            if getattr(self.model.config, "num_labels", 2) != 2:
                raise ValueError("Expected a binary sequence classification model (num_labels=2).")

            self.model.to(self.device)
            self.model.eval()
            self.using_fallback = False
            self.model_version = (
                "distilbert-insurance-fraud-adapted-v1"
                if "adapted" in self.model_path.name.lower()
                else "distilbert-insurance-fraud-v1"
            )
        except Exception as exc:
            self.tokenizer = None
            self.model = None
            if not self.allow_fallback:
                raise
            logger.warning(
                "Failed to load DistilBERT from %s (%s); using keyword fallback.",
                self.model_path,
                exc,
            )
            self._enable_fallback()

    @staticmethod
    def _extract_cues(narrative: str) -> List[str]:
        text_lower = narrative.lower()
        return [cue for cue in SUSPICIOUS_CUES if cue in text_lower]

    def predict(
        self,
        claim_id: str,
        narrative: str = "",
        **kwargs: Any,
    ) -> AgentMessage:
        if not isinstance(narrative, str):
            narrative = "" if narrative is None else str(narrative)

        triggered = self._extract_cues(narrative)

        if self.using_fallback or self.model is None or self.tokenizer is None:
            base_score = 0.18 + 0.18 * len(triggered)
            suspicion_score = min(0.95, max(0.05, base_score))
            label = "suspicious" if suspicion_score >= self.threshold else "normal"
            top_tokens = triggered[:5]
        else:
            import torch

            inputs = self.tokenizer(
                narrative,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.MAX_LENGTH,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits
                probabilities = torch.softmax(logits, dim=-1)[0]
                suspicion_score = float(probabilities[1].item())

            label = "suspicious" if suspicion_score >= self.threshold else "normal"
            token_weights = self.explain(narrative)
            top_tokens = list(token_weights.keys())[:5] if token_weights else triggered[:5]

        confidence = suspicion_score if label == "suspicious" else 1.0 - suspicion_score

        return AgentMessage(
            claim_id=str(claim_id),
            agent=self.agent_name,
            output={
                "suspicion_score": round(suspicion_score, 4),
                "label": label,
                "top_tokens": top_tokens,
            },
            confidence=round(max(suspicion_score, 1.0 - suspicion_score, confidence), 4),
            model_version=self.model_version,
        )

    def explain(self, narrative: str) -> Dict[str, float]:
        """Return normalized token-importance weights for a claim narrative.

        When DistilBERT is loaded, aggregates mean attention weights across layers
        and heads. In fallback mode, assigns uniform weight to triggered cues.
        """
        if not isinstance(narrative, str) or not narrative.strip():
            return {}

        if self.using_fallback or self.model is None or self.tokenizer is None:
            triggered = self._extract_cues(narrative)
            if not triggered:
                return {}
            weight = round(1.0 / len(triggered), 4)
            return {cue: weight for cue in triggered}

        import torch

        inputs = self.tokenizer(
            narrative,
            return_tensors="pt",
            truncation=True,
            max_length=self.MAX_LENGTH,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)

        if not getattr(outputs, "attentions", None):
            return {}

        attentions = torch.stack(outputs.attentions)
        mean_attention = attentions.mean(dim=0).mean(dim=1)
        weights = mean_attention[0].mean(dim=0)

        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        special_tokens = {
            self.tokenizer.cls_token,
            self.tokenizer.sep_token,
            self.tokenizer.pad_token,
        }

        aggregated: Dict[str, float] = defaultdict(float)
        for token, weight in zip(tokens, weights):
            if token not in special_tokens:
                aggregated[token] += float(weight.item())

        total = sum(aggregated.values())
        if total <= 0:
            return {}

        normalized = {
            token: round(weight / total, 4) for token, weight in aggregated.items()
        }
        return dict(sorted(normalized.items(), key=lambda item: item[1], reverse=True))
