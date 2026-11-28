"""End-to-end tests for Part C (Tabular & Decision Agents) and full ClaimCoordinator."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict

from PIL import Image
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.decision_agent import DecisionAgent
from agents.tabular_agent import TabularAgent
from agents.text_agent import TextAgent
from agents.vision_agent import VisionAgent
from orchestrator.coordinator import ClaimCoordinator

TABULAR_MODEL_PATH = ROOT_DIR / "models" / "tabular_agent.joblib"
DECISION_MODEL_PATH = ROOT_DIR / "models" / "decision_agent.joblib"
DEMO_ASSETS_DIR = ROOT_DIR / "app" / "demo_assets"

CANONICAL_CASES: Dict[str, Dict[str, Any]] = {
    "Clearly Honest": {
        "photo": DEMO_ASSETS_DIR / "honest_severe.jpg",
        "claim_id": "C-0101",
        "incident_severity": "Total Loss",
        "total_claim_amount": 22500,
        "months_as_customer": 64,
        "witnesses": 2,
        "police_report_available": "YES",
        "narrative": (
            "On Tuesday October 12 at 08:30 AM at the Route 9 intersection, a delivery "
            "truck ran a red light and struck the passenger side of my vehicle at high speed. "
            "Two witnesses gave statements and the police officer filed report #PR-8821 on site."
        ),
    },
    "Clearly Fraudulent": {
        "photo": DEMO_ASSETS_DIR / "fraud_minor_scratch.jpg",
        "claim_id": "C-0412",
        "incident_severity": "Total Loss",
        "total_claim_amount": 38500,
        "months_as_customer": 2,
        "witnesses": 0,
        "police_report_available": "NO",
        "narrative": (
            "Car was completely totaled somewhere on a dark road late at night, cannot "
            "remember the exact street. No witnesses and no police report. Urgent payout "
            "needed immediately via wire transfer ASAP."
        ),
    },
    "Borderline": {
        "photo": DEMO_ASSETS_DIR / "borderline_moderate.jpg",
        "claim_id": "C-0289",
        "incident_severity": "Total Loss",
        "total_claim_amount": 16200,
        "months_as_customer": 14,
        "witnesses": 0,
        "police_report_available": "YES",
        "narrative": (
            "Side collision in a parking garage. Rear right passenger door was dented "
            "and rear tire deflated. No witnesses stopped, police report was filed the next day."
        ),
    },
}


def test_trained_tabular_agent_loads_and_scores() -> None:
    assert TABULAR_MODEL_PATH.exists(), f"Expected trained TabularAgent at {TABULAR_MODEL_PATH}"
    agent = TabularAgent.load(TABULAR_MODEL_PATH)
    assert agent.model is not None
    assert len(agent.feature_columns) >= 30

    honest_msg = agent.predict(
        claim_id="TAB-HONEST",
        claim_fields={
            "incident_severity": "Minor Damage",
            "total_claim_amount": 3200,
            "months_as_customer": 84,
            "witnesses": 2,
            "police_report_available": "YES",
        },
    )
    fraud_msg = agent.predict(
        claim_id="TAB-FRAUD",
        claim_fields={
            "incident_severity": "Major Damage",
            "total_claim_amount": 48000,
            "months_as_customer": 2,
            "witnesses": 0,
            "police_report_available": "NO",
        },
    )

    for msg in (honest_msg, fraud_msg):
        payload = msg.to_dict()
        assert payload["agent"] == "tabular"
        assert payload["model_version"] == "rf-tabular-v1"
        assert 0.0 <= payload["output"]["risk_score"] <= 1.0
        assert 0.0 <= payload["confidence"] <= 1.0


def test_trained_decision_agent_loads_fuses_and_explains() -> None:
    assert DECISION_MODEL_PATH.exists(), f"Expected trained DecisionAgent at {DECISION_MODEL_PATH}"
    decision_agent = DecisionAgent.load(DECISION_MODEL_PATH)
    assert decision_agent.model is not None
    assert 0.0 < decision_agent.audit_threshold < 1.0

    honest_decision = decision_agent.predict(
        claim_id="DEC-HONEST",
        vision_msg={
            "output": {
                "severity": "severe",
                "probabilities": {"minor": 0.02, "moderate": 0.08, "severe": 0.90},
            }
        },
        text_msg={"output": {"suspicion_score": 0.08, "label": "normal", "top_tokens": []}},
        tabular_msg={"output": {"risk_score": 0.12}},
        claim_fields={
            "incident_severity": "Total Loss",
            "total_claim_amount": 22000,
            "months_as_customer": 64,
            "witnesses": 2,
            "police_report_available": "YES",
        },
    )

    fraud_decision = decision_agent.predict(
        claim_id="DEC-FRAUD",
        vision_msg={
            "output": {
                "severity": "minor",
                "probabilities": {"minor": 0.92, "moderate": 0.06, "severe": 0.02},
            }
        },
        text_msg={
            "output": {
                "suspicion_score": 0.88,
                "label": "suspicious",
                "top_tokens": ["urgent", "no witnesses"],
            }
        },
        tabular_msg={"output": {"risk_score": 0.78}},
        claim_fields={
            "incident_severity": "Total Loss",
            "total_claim_amount": 38500,
            "months_as_customer": 2,
            "witnesses": 0,
            "police_report_available": "NO",
        },
    )

    h_out = honest_decision.output
    f_out = fraud_decision.output

    assert h_out["decision"] in ("validate", "audit")
    assert f_out["decision"] in ("validate", "audit")
    assert f_out["audit_probability"] > h_out["audit_probability"]
    assert f_out["severity_mismatch"]["severity_gap_discrete"] == 2.0
    assert len(f_out["top_factors"]) > 0
    assert isinstance(f_out["reason"], str) and len(f_out["reason"]) > 10


@pytest.mark.parametrize("parallel_agents", [True, False])
def test_coordinator_across_prepared_demo_cases(parallel_agents: bool) -> None:
    vision_agent = VisionAgent(
        weights_path="auto",
        backbone_name="mobilenet_v3_large",
        pretrained_fallback=False,
    )
    text_agent = TextAgent(allow_fallback=True)
    coord = ClaimCoordinator(
        vision_agent=vision_agent,
        text_agent=text_agent,
        parallel_agents=parallel_agents,
    )

    for case_name, preset in CANONICAL_CASES.items():
        assert preset["photo"].exists(), f"Missing demo photo for {case_name}: {preset['photo']}"
        photo = Image.open(preset["photo"]).convert("RGB")

        results = coord.audit_claim(
            claim_id=preset["claim_id"],
            image_input=photo,
            narrative=preset["narrative"],
            claim_fields={
                "incident_severity": preset["incident_severity"],
                "total_claim_amount": preset["total_claim_amount"],
                "months_as_customer": preset["months_as_customer"],
                "witnesses": preset["witnesses"],
                "police_report_available": preset["police_report_available"],
            },
        )

        assert set(results.keys()) == {"vision", "text", "tabular", "decision"}
        for agent_key in ("vision", "text", "tabular", "decision"):
            envelope = results[agent_key]
            assert envelope["claim_id"] == preset["claim_id"]
            assert envelope["agent"] == agent_key
            assert 0.0 <= envelope["confidence"] <= 1.0
            assert isinstance(envelope["model_version"], str) and len(envelope["model_version"]) > 0


def test_streamlit_app_smoke() -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(str(ROOT_DIR / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
