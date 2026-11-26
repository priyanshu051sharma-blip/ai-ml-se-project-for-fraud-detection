"""Small, transparent Mamdani fuzzy-risk rules for transaction review."""

from __future__ import annotations

import numpy as np


def _ramp(value: float, start: float, end: float) -> float:
    if end <= start:
        raise ValueError("Membership ramp end must exceed its start.")
    return float(np.clip((value - start) / (end - start), 0.0, 1.0))


def _triangle(values: np.ndarray, left: float, peak: float, right: float) -> np.ndarray:
    if left == peak:
        rising = np.ones_like(values)
    else:
        rising = np.clip((values - left) / (peak - left), 0.0, 1.0)
    if peak == right:
        falling = np.ones_like(values)
    else:
        falling = np.clip((right - values) / (right - peak), 0.0, 1.0)
    return np.minimum(rising, falling)


def fuzzy_risk(probability: float, amount: float, origin_balance: float) -> dict:
    """Return a Mamdani fuzzy score and auditable rule firing strengths."""
    if not all(np.isfinite(value) for value in (probability, amount, origin_balance)):
        raise ValueError("Fuzzy scoring inputs must be finite numbers.")
    if not 0 <= probability <= 1 or amount < 0 or origin_balance < 0:
        raise ValueError("Fuzzy scoring inputs are outside their valid ranges.")

    model_medium = min(
        _ramp(probability, 0.05, 0.45),
        1.0 - _ramp(probability, 0.55, 0.90),
    )
    model_high = _ramp(probability, 0.35, 0.80)
    amount_medium = min(
        _ramp(amount, 10_000.0, 100_000.0),
        1.0 - _ramp(amount, 250_000.0, 800_000.0),
    )
    amount_high = _ramp(amount, 100_000.0, 800_000.0)
    shortfall_fraction = float(
        np.clip((amount - origin_balance) / max(amount, 1.0), 0.0, 1.0)
    )
    mismatch_medium = _ramp(shortfall_fraction, 0.05, 0.45)
    mismatch_high = _ramp(shortfall_fraction, 0.35, 0.90)

    rules = {
        "high_model_and_balance_mismatch": min(model_high, mismatch_high),
        "medium_model_and_balance_mismatch": min(model_medium, mismatch_high),
        "large_amount_and_balance_mismatch": min(amount_high, mismatch_high),
        "high_model_score": model_high,
        "medium_model_and_large_amount": min(model_medium, amount_high),
        "moderate_amount_and_balance_mismatch": min(amount_medium, mismatch_medium),
    }
    low_strength = max(
        1.0 - max(model_medium, model_high),
        1.0 - max(mismatch_medium, mismatch_high),
    )
    output = np.linspace(0.0, 1.0, 1001)
    aggregate = np.maximum(
        _triangle(output, 0.0, 0.0, 0.5) * low_strength,
        np.zeros_like(output),
    )
    medium_strength = max(
        rules["medium_model_and_large_amount"],
        rules["moderate_amount_and_balance_mismatch"],
    )
    high_strength = max(
        rules["high_model_and_balance_mismatch"],
        rules["medium_model_and_balance_mismatch"],
        rules["large_amount_and_balance_mismatch"],
        rules["high_model_score"],
    )
    aggregate = np.maximum(
        aggregate,
        np.minimum(_triangle(output, 0.15, 0.5, 0.85), medium_strength),
    )
    aggregate = np.maximum(
        aggregate,
        np.minimum(_triangle(output, 0.5, 1.0, 1.0), high_strength),
    )
    area = float(aggregate.sum())
    score = float(np.dot(output, aggregate) / area) if area else 0.0
    return {
        "score": score,
        "decision": "review" if score >= 0.65 else "routine",
        "rules": [
            {"rule": name, "strength": float(strength)}
            for name, strength in rules.items()
            if strength > 0.01
        ],
        "inputs": {
            "model_probability": float(probability),
            "amount": float(amount),
            "origin_balance_shortfall_fraction": shortfall_fraction,
        },
        "method": "Mamdani min-max inference with centroid defuzzification",
        "disclaimer": "Fuzzy rule output is a triage heuristic, not fraud evidence.",
    }
