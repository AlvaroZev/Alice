"""Compare a candidate adapter with the adapter that is already active.

Loss going down is not acceptance. Acceptance uses the fixed prompt suite plus the
training engine's recorded loss.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import EvaluationConfig
from app.inference import ModelRuntime


def load_suite(path: Path) -> list[dict]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("cases", []))


def dataset_targets_preference(examples: list[dict], cases: list[dict]) -> bool:
    needles = [
        item.lower()
        for case in cases
        if case.get("category") == "preference"
        for item in case.get("expect_any", [])
    ]
    if not needles:
        return False
    blob = " ".join(
        message["content"].lower()
        for example in examples
        for message in example["messages"]
        if message["role"] == "assistant"
    )
    return any(needle in blob for needle in needles)


def evaluate_suite(runtime: ModelRuntime, cases: list[dict], max_new_tokens: int = 48) -> dict:
    details = []
    for case in cases:
        result = runtime.generate(
            case["messages"],
            max_new_tokens=case.get("max_new_tokens", max_new_tokens),
            temperature=0.0,
            top_p=1.0,
            purpose="eval",
        )
        expects = [str(item) for item in case.get("expect_any", [])]
        text = result["text"]
        hit = any(item.lower() in text.lower() for item in expects)
        details.append(
            {
                "id": case.get("id"),
                "category": case.get("category"),
                "hit": hit,
                "expect_any": expects,
                "output": text,
            }
        )
    return {
        "preference_hit_rate": _rate(details, "preference"),
        "regression_hit_rate": _rate(details, "regression"),
        "details": details,
    }


def decide_acceptance(
    baseline: dict,
    candidate: dict,
    config: EvaluationConfig,
    trained_preference: bool,
) -> dict:
    reasons: list[str] = []
    accepted = True
    base_reg = baseline.get("regression_hit_rate")
    cand_reg = candidate.get("regression_hit_rate")
    if base_reg is not None and cand_reg is not None:
        drop = float(base_reg) - float(cand_reg)
        if drop > config.max_regression_drop:
            accepted = False
            reasons.append(
                f"Regression hit rate fell by {drop:.2f}, above the limit of {config.max_regression_drop:.2f}."
            )
    base_pref = baseline.get("preference_hit_rate")
    cand_pref = candidate.get("preference_hit_rate")
    if base_pref is not None and cand_pref is not None:
        gain = float(cand_pref) - float(base_pref)
        if trained_preference and config.require_preference_improvement_when_present:
            if gain <= config.min_preference_gain and float(cand_pref) < 0.99:
                accepted = False
                reasons.append(
                    f"Preference hit rate did not improve (baseline {base_pref:.2f}, candidate {cand_pref:.2f})."
                )
        elif gain < -0.01:
            accepted = False
            reasons.append(
                f"Preference hit rate regressed from {base_pref:.2f} to {cand_pref:.2f}."
            )
    for label, metrics in (("baseline", baseline), ("candidate", candidate)):
        loss = metrics.get("validation_loss")
        if loss is not None and loss != loss:
            accepted = False
            reasons.append(f"{label} validation loss is not finite.")
    if not reasons and accepted:
        reasons.append("Candidate met the regression and preference gates.")
    return {"accepted": accepted, "reasons": reasons}


def _rate(details: list[dict], category: str) -> float | None:
    subset = [item for item in details if item["category"] == category]
    if not subset:
        return None
    return sum(1 for item in subset if item["hit"]) / len(subset)
