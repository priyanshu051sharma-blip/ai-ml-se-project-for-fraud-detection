"""Deterministic, evidence-bounded agent workflow for transaction review."""

from __future__ import annotations

from typing import Any


def orchestrate_review(
    *,
    transaction: dict[str, Any],
    probability: float,
    threshold: float,
    prediction: bool,
    fuzzy: dict[str, Any],
    explanation: dict[str, Any],
    assessment: dict[str, Any],
    source: str,
    alert_id: int | None,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Coordinate model, data-quality, policy, and scenario-review agents."""
    amount = float(transaction["amount"])
    origin_balance = float(transaction["oldbalanceOrg"])
    destination_balance = float(transaction["oldbalanceDest"])
    shortfall = amount > origin_balance
    leading_factors = explanation["feature_contributions"][:3]
    source_is_synthetic = source in {"simulated", "demo_review"}

    model_agent = {
        "name": "Model analyst",
        "status": "review_signal" if prediction else "below_threshold",
        "finding": assessment["decision_reason"],
        "rationale": assessment["factor_reason"],
        "evidence": [
            "Active model probability and validation-selected threshold",
            *[item["label"] for item in leading_factors],
        ],
        "limitations": explanation["interpretation_note"],
    }
    data_quality_agent = {
        "name": "Input and context reviewer",
        "status": "check_required" if shortfall or destination_balance == 0 else "limited_context",
        "findings": [
            f"Amount exceeds the recorded origin balance by {amount - origin_balance:,.2f}."
            if shortfall
            else "Amount does not exceed the recorded origin balance.",
            "Destination balance is zero; transaction timing and ledger semantics are unavailable."
            if destination_balance == 0
            else "Destination balance is present in the submitted snapshot.",
        ],
        "unknowns": assessment["missing_context"],
    }
    policy_agent = {
        "name": "Policy evidence reviewer",
        "status": "evidence_found" if evidence else "no_matching_evidence",
        "finding": (
            "Retrieved relevant stored review guidance."
            if evidence
            else "No stored guidance matched the review query."
        ),
        "citations": [
            {
                "document_id": item["document_id"],
                "source": item["source"],
                "excerpt": item["text"],
                "relevance": item["relevance"],
            }
            for item in evidence
        ],
    }
    scenario_agent = {
        "name": "Conditional scenario planner",
        "forecastability": "not_estimable_from_single_transaction",
        "finding": (
            "Future transaction behavior cannot be predicted from this single snapshot. "
            "The items below are conditional review scenarios, not likelihood estimates."
        ),
        "scenarios": [
            {
                "condition": "If the amount/balance mismatch is confirmed against the ledger",
                "possible_next_event": "Further transfers or cash-outs may warrant review under approved policy.",
                "check": "Compare authorized account history, transaction timing, and counterparty context.",
            },
            {
                "condition": "If the mismatch is explained by stale or differently timed balances",
                "possible_next_event": "The signal may be a data-quality artifact rather than unusual activity.",
                "check": "Confirm balance semantics, currency, duplicate events, and upstream data quality.",
            },
            {
                "condition": "If independent context does not corroborate concern",
                "possible_next_event": "No adverse conclusion is supported by this model output alone.",
                "check": "Document the evidence reviewed and follow the authorized disposition process.",
            },
        ],
    }

    actions = [
        {
            "priority": "high" if prediction else "normal",
            "action": "Independently verify transaction data and balance timing.",
            "owner": "authorized human reviewer",
            "automated": False,
        },
        {
            "priority": "high" if prediction else "normal",
            "action": "Review authorized account history and corroborating context; record sources and timestamps.",
            "owner": "authorized human reviewer",
            "automated": False,
        },
        {
            "priority": "normal",
            "action": "Open or update an investigation case when warranted by independent evidence.",
            "owner": "authorized human reviewer",
            "automated": False,
            "alert_id": alert_id,
        },
    ]
    if not prediction:
        actions.insert(
            0,
            {
                "priority": "normal",
                "action": "Do not treat a below-threshold result as proof that the transaction is safe.",
                "owner": "authorized human reviewer",
                "automated": False,
            },
        )

    return {
        "orchestration_version": "1.0",
        "mode": "deterministic evidence-bounded coordination",
        "decision": "review_signal" if prediction else "below_threshold",
        "summary": (
            "A model review signal and supporting checks are ready for human investigation."
            if prediction
            else "No model review alert was raised; this does not rule out risk."
        ),
        "source_context": "synthetic demonstration data, not customer activity"
        if source_is_synthetic
        else "submitted transaction snapshot; external context is not connected",
        "agents": [model_agent, data_quality_agent, policy_agent, scenario_agent],
        "recommended_actions": actions,
        "alert": {
            "created": alert_id is not None,
            "alert_id": alert_id,
            "status": "open" if alert_id is not None else "not_created",
        },
        "decision_boundary": (
            "Recommendations only. No transaction is blocked, declined, frozen, or reported "
            "automatically. Fuzzy output is a separate uncalibrated heuristic, not another probability."
        ),
        "fuzzy_signal": {
            "score": fuzzy["score"],
            "decision": fuzzy["decision"],
            "interpretation": "separate heuristic; not a probability or independent evidence",
        },
        "model_probability": float(probability),
        "decision_threshold": float(threshold),
    }