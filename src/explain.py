"""Transaction-level model explanations and waterfall visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit


RBI_FRAUD_DIRECTIONS_URL = (
    "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12702&Mode=0"
)


def _feature_label(feature: str) -> str:
    if feature.startswith("categorical__type_"):
        return f"Transaction type: {feature.removeprefix('categorical__type_')}"
    labels = {
        "step": "Transaction step",
        "type": "Transaction type",
        "amount": "Transaction amount",
        "oldbalanceOrg": "Origin balance before transaction",
        "oldbalanceDest": "Destination balance before transaction",
        "numeric__step": "Transaction step",
        "numeric__amount": "Transaction amount",
        "numeric__oldbalanceOrg": "Origin balance before transaction",
        "numeric__oldbalanceDest": "Destination balance before transaction",
        "numeric__amount_to_origin_balance": "Amount relative to origin balance",
        "numeric__amount_to_destination_balance": (
            "Amount relative to destination balance"
        ),
        "numeric__origin_balance_shortfall": (
            "Amount minus origin balance before transaction"
        ),
    }
    return labels.get(feature, feature.replace("__", ": ").replace("_", " "))


def explain_prediction(bundle: dict, transaction: pd.DataFrame) -> dict:
    pipeline = bundle["pipeline"]
    engineered = pipeline.named_steps["features"].transform(transaction)
    transformed = pipeline.named_steps["preprocessor"].transform(engineered)
    classifier = pipeline.named_steps["classifier"]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(classifier, "get_booster"):
        import xgboost as xgb

        matrix = xgb.DMatrix(transformed, feature_names=list(feature_names))
        values = classifier.get_booster().predict(matrix, pred_contribs=True)[0]
        method = "XGBoost TreeSHAP (pred_contribs)"
        base_value = float(values[-1])
        contributions = values[:-1]
        output_space = "raw margin (log-odds)"
        model_margin = float(base_value + contributions.sum())
        probability = float(expit(model_margin))
        formatted = [
            {
                "feature": str(name),
                "label": _feature_label(str(name)),
                "value": float(value),
                "direction": "increases" if value > 0 else "decreases" if value < 0 else "neutral",
            }
            for name, value in zip(feature_names, contributions)
        ]
        reconstructs_prediction = True
        interpretation_note = (
            "TreeSHAP contributions describe this model's additive output; they are "
            "not causal effects and do not prove fraud."
        )
    elif hasattr(classifier, "coef_"):
        transformed_array = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
        coefficients = classifier.coef_[0]
        contributions = transformed_array[0] * coefficients
        base_value = float(classifier.intercept_[0])
        method = "Exact additive logistic-regression contributions (not SHAP)"
        output_space = "raw margin (log-odds)"
        probability = float(expit(base_value + contributions.sum()))
        formatted = [
            {
                "feature": str(name),
                "label": _feature_label(str(name)),
                "value": float(value),
                "direction": "increases" if value > 0 else "decreases" if value < 0 else "neutral",
            }
            for name, value in zip(feature_names, contributions)
        ]
        reconstructs_prediction = True
        interpretation_note = (
            "Contributions describe this model's additive output; they are not causal "
            "effects and do not prove fraud."
        )
    else:
        metadata = bundle["metadata"]
        feature_columns = metadata.get("features", [])
        reference_values = metadata.get("explanation_reference", {})
        if not feature_columns or any(column not in reference_values for column in feature_columns):
            raise ValueError(
                "The selected model requires a recorded feature reference for local sensitivity explanations."
            )
        reference = pd.DataFrame(
            [{column: reference_values[column] for column in feature_columns}]
        )
        base_value = float(pipeline.predict_proba(reference)[0, 1])
        contributions = []
        formatted = []
        for column in feature_columns:
            changed = reference.copy()
            changed.loc[0, column] = transaction.iloc[0][column]
            delta = float(pipeline.predict_proba(changed)[0, 1] - base_value)
            contributions.append(delta)
            formatted.append(
                {
                    "feature": column,
                    "label": _feature_label(column),
                    "value": delta,
                    "direction": "increases" if delta > 0 else "decreases" if delta < 0 else "neutral",
                }
            )
        probability = float(pipeline.predict_proba(transaction)[0, 1])
        method = "One-feature-at-a-time probability sensitivity vs training reference"
        output_space = "probability change from reference"
        reconstructs_prediction = False
        interpretation_note = (
            "Each value changes one input from the training median/mode reference. "
            "These effects are non-additive, depend on the reference, and are not causal."
        )
    formatted.sort(key=lambda row: abs(row["value"]), reverse=True)
    return {
        "method": method,
        "output_space": output_space,
        "base_value": base_value,
        "sum_of_contributions": float(np.sum(contributions)),
        "fraud_probability_from_explanation": probability,
        "reconstructs_prediction": reconstructs_prediction,
        "feature_contributions": formatted,
        "interpretation_note": interpretation_note,
    }


def build_review_assessment(
    *,
    transaction: dict,
    probability: float,
    threshold: float,
    prediction: bool,
    model_version: str,
    source: str,
    created_at: str | None,
    explanation: dict,
    metadata: dict,
) -> dict:
    """Build a human-readable, evidence-bounded explanation for a review signal."""
    contributions = explanation["feature_contributions"]
    upward = [item for item in contributions if item["value"] > 0]
    downward = [item for item in contributions if item["value"] < 0]
    upward.sort(key=lambda item: item["value"], reverse=True)
    downward.sort(key=lambda item: item["value"])
    margin = probability - threshold

    if prediction:
        decision_reason = (
            f"The model returned {probability:.2%}, meeting or exceeding its "
            f"{threshold:.2%} review threshold by {margin * 100:.2f} percentage "
            "points. This is a model-triggered review signal, not a fraud finding."
        )
    else:
        decision_reason = (
            f"The model returned {probability:.2%}, below its "
            f"{threshold:.2%} review threshold by {abs(margin) * 100:.2f} "
            "percentage points. A below-threshold result does not rule out fraud."
        )

    if upward:
        leading_factor = upward[0]
        factor_reason = (
            f"The strongest feature contribution pushing the model output upward "
            f"was {leading_factor['label']} ({leading_factor['value']:+.4f} "
            f"{explanation['output_space']})."
        )
    else:
        factor_reason = (
            "No individual feature contribution pushed the model output upward; "
            "the combined model output still determines the threshold result."
        )
    amount = float(transaction["amount"])
    origin_balance = float(transaction["oldbalanceOrg"])
    destination_balance = float(transaction["oldbalanceDest"])
    origin_shortfall = amount - origin_balance

    def ratio_fact(balance: float) -> float | str:
        if abs(balance) <= 1e-9:
            return "Unavailable for zero balance; model preprocessing imputes the training median"
        return amount / balance

    source_label = {
        "manual": "Manually submitted",
        "simulated": "Synthetic simulator",
        "demo_review": "Synthetic demonstration case",
    }.get(source, source)
    factor_note = (
        "These are one-feature-at-a-time sensitivities from a training reference; "
        "they are non-additive."
        if not explanation["reconstructs_prediction"]
        else "Contributions describe model output, not causation, intent, or proof."
    )
    model_limitations = metadata.get(
        "sample_size_warning",
        "Model validation limitations were not recorded in the artifact metadata.",
    )

    return {
        "decision": "review" if prediction else "not_flagged",
        "decision_reason": decision_reason,
        "factor_reason": factor_reason,
        "factor_note": factor_note,
        "probability": probability,
        "threshold": threshold,
        "margin_percentage_points": margin * 100,
        "source": source,
        "source_label": source_label,
        "created_at": created_at,
        "model_version": model_version,
        "model_type": metadata.get("model_type", "Unknown model type"),
        "model_limitations": model_limitations,
        "transaction_facts": [
            {"label": "Transaction type", "value": str(transaction["type"])},
            {"label": "Amount", "value": amount},
            {"label": "Dataset step", "value": transaction["step"]},
            {"label": "Origin balance before transaction", "value": origin_balance},
            {
                "label": "Destination balance before transaction",
                "value": float(transaction["oldbalanceDest"]),
            },
            {
                "label": "Amount minus origin pre-transaction balance",
                "value": origin_shortfall,
            },
            {
                "label": "Amount relative to origin balance",
                "value": ratio_fact(origin_balance),
            },
            {
                "label": "Amount relative to destination balance",
                "value": ratio_fact(destination_balance),
            },
            {
                "label": "Amount units / currency",
                "value": "Not specified in the source transaction data",
            },
        ],
        "positive_factors": upward[:5],
        "negative_factors": downward[:5],
        "missing_context": [
            "Currency and amount units are not identified by the input data; no INR assumption is made.",
            "Account identifiers are intentionally excluded from storage and display.",
            "Account history, transaction velocity, beneficiary/counterparty history, device, authentication, channel, customer profile, and live ledger evidence are not supplied to this model.",
            "Only pre-transaction balances are available; the actual posting and resulting balances cannot be verified here.",
            "The amount-versus-origin-balance difference is an input-derived signal, not proof of an overdraft or ledger mismatch.",
        ],
        "review_checklist": [
            "Verify the original transaction, timestamp, currency/units, posting status, and before/after ledger entries in authorized source systems.",
            "Compare with the customer's established activity, transaction velocity, beneficiary/counterparty history, and relevant contextual alerts; these data are not available to this model.",
            "Validate authorization and authentication using approved institutional processes, and record the evidence source and review time.",
            "Document findings and route credible concerns through the institution's approved fraud-risk and compliance process; do not treat this score as a confirmed fraud classification.",
            "For institutions and cases within scope, follow the applicable RBI direction and institutional process before formal fraud classification, including required notice, response opportunity, and reasoned decision.",
        ],
        "rbi_guidance": {
            "title": (
                "RBI (Fraud Risk Management in Commercial Banks, including RRBs, "
                "and All India Financial Institutions) Directions, 2024"
            ),
            "published": "15 July 2024",
            "url": RBI_FRAUD_DIRECTIONS_URL,
            "applicability": (
                "These directions apply to the specified commercial banks, RRBs, "
                "and AIFIs. Confirm the institution and transaction's applicable "
                "regulatory framework; other institution types may have separate directions."
            ),
            "alignment": [
                {
                    "section": "3.1.1, 3.1.3 and 3.1.5",
                    "practice": (
                        "Treat a signal as a prompt for deeper investigation, use "
                        "institution-approved indicators and turnaround times, and "
                        "validate the early-warning framework."
                    ),
                },
                {
                    "section": "2.1.1, 2.1.1.2 and 2.1.1.4",
                    "practice": (
                        "Do not equate an automated alert with formal fraud classification; "
                        "the applicable process includes transaction details, a response "
                        "opportunity of at least 21 days, and a reasoned order."
                    ),
                },
            ],
            "model_threshold_note": (
                "The threshold shown here was selected from this project's synthetic "
                "validation data; it is not an RBI-prescribed probability threshold."
            ),
            "disclaimer": (
                "This research prototype is not RBI-certified and does not establish "
                "regulatory compliance."
            ),
        },
    }


def save_waterfall(explanation: dict, output_path: Path) -> Path:
    rows = list(reversed(explanation["feature_contributions"][:12]))
    labels = [row["feature"] for row in rows]
    values = [row["value"] for row in rows]
    colors = ["#cf3c4f" if value > 0 else "#2f73b7" for value in values]
    height = max(4.0, 0.35 * len(rows) + 1.7)
    figure, axis = plt.subplots(figsize=(10, height))
    axis.barh(labels, values, color=colors)
    axis.axvline(0, color="#354052", linewidth=0.8)
    axis.set_xlabel(f"Change in {explanation['output_space']}")
    axis.set_title(
        "Transaction-level model feature contributions"
        if explanation.get("reconstructs_prediction", True)
        else "One-feature-at-a-time model sensitivity"
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    return output_path
