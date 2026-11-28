import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from agents.text_agent import TextAgent


def main():

    agent = TextAgent()

    test_narratives = [
        {
            "claim_id": "TEST-001",
            "narrative": (
                "The vehicle was involved in a minor collision "
                "in a parking area. No injuries were reported."
            ),
        },
        {
            "claim_id": "TEST-002",
            "narrative": (
                "The accident happened on a dark road. "
                "There were no witnesses and no police report. "
                "The claimant requested an immediate cash payment."
            ),
        },
    ]

    for claim in test_narratives:

        result = agent.predict(
            claim_id=claim["claim_id"],
            narrative=claim["narrative"],
        )

        print("\n==============================")
        print("Claim ID:", result.claim_id)
        print("Agent:", result.agent)
        print("Output:", result.output)
        print("Confidence:", result.confidence)
        print("Model version:", result.model_version)
        print("==============================")


if __name__ == "__main__":
    main()
