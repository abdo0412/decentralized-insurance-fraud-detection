"""Unit tests for Part B (Text Agent contract, fallback, and explainability)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.text_agent import FINAL_THRESHOLD, TextAgent

MODEL_PATH = ROOT_DIR / "models" / "distilbert_insurance_fraud"


def test_text_agent_fallback_contract(tmp_path: Path) -> None:
    missing_dir = tmp_path / "nonexistent_model"
    agent = TextAgent(model_path=missing_dir, allow_fallback=True)
    assert agent.using_fallback is True
    assert agent.threshold == pytest.approx(FINAL_THRESHOLD)

    narrative = (
        "The accident occurred on a dark road at night. "
        "No witnesses were present and no police report was filed. "
        "Urgent cash payout needed ASAP."
    )
    msg = agent.predict(claim_id="TEST-001", narrative=narrative)
    payload = msg.to_dict()

    assert payload["claim_id"] == "TEST-001"
    assert payload["agent"] == "text"
    assert 0.0 <= payload["output"]["suspicion_score"] <= 1.0
    assert payload["output"]["suspicion_score"] >= FINAL_THRESHOLD
    assert payload["output"]["label"] == "suspicious"
    assert len(payload["output"]["top_tokens"]) > 0
    assert 0.0 <= payload["confidence"] <= 1.0

    explanation = agent.explain(narrative)
    assert isinstance(explanation, dict)
    assert len(explanation) > 0
    assert pytest.approx(sum(explanation.values()), abs=0.02) == 1.0


def test_text_agent_handles_benign_empty_and_none_inputs(tmp_path: Path) -> None:
    agent = TextAgent(model_path=tmp_path / "missing", allow_fallback=True)

    benign_msg = agent.predict(
        claim_id="BENIGN-01",
        narrative=(
            "Minor rear bumper contact in a supermarket parking lot at 2 PM. "
            "Two witnesses gave statements and a police report was filed on site."
        ),
    )
    assert benign_msg.output["label"] == "normal"
    assert benign_msg.output["suspicion_score"] < FINAL_THRESHOLD

    empty_msg = agent.predict(claim_id="EMPTY-01", narrative="")
    assert empty_msg.output["label"] == "normal"
    assert agent.explain("") == {}

    none_msg = agent.predict(claim_id="NONE-01", narrative=None)  # type: ignore[arg-type]
    assert 0.0 <= none_msg.output["suspicion_score"] <= 1.0
    assert agent.explain(None) == {}  # type: ignore[arg-type]


def test_text_agent_strict_mode_raises_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        TextAgent(model_path=tmp_path / "missing_model", allow_fallback=False)


@pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="Fine-tuned DistilBERT weights not present in models/distilbert_insurance_fraud",
)
def test_text_agent_distilbert_inference() -> None:
    agent = TextAgent(model_path=MODEL_PATH, allow_fallback=False)
    assert agent.using_fallback is False

    narrative = (
        "The accident occurred at night on a dark road. No witnesses were present "
        "and no police report was filed. Urgent cash payout requested immediately."
    )
    msg = agent.predict(claim_id="DISTIL-001", narrative=narrative)
    payload = msg.to_dict()

    assert payload["claim_id"] == "DISTIL-001"
    assert payload["agent"] == "text"
    assert payload["model_version"] == "distilbert-insurance-fraud-v1"
    assert 0.0 <= payload["output"]["suspicion_score"] <= 1.0
    assert payload["output"]["label"] in {"suspicious", "normal"}
    assert 0.0 <= payload["confidence"] <= 1.0

    explanation = agent.explain(narrative)
    assert isinstance(explanation, dict)
    assert len(explanation) > 0
    assert pytest.approx(sum(explanation.values()), abs=0.05) == 1.0
