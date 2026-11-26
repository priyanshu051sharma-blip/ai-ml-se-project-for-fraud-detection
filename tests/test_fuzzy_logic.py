from __future__ import annotations

import pytest

from src.fuzzy_logic import fuzzy_risk


def test_fuzzy_score_is_bounded_and_explains_fired_rules() -> None:
    result = fuzzy_risk(probability=0.8, amount=600_000, origin_balance=20_000)

    assert 0 <= result["score"] <= 1
    assert result["decision"] == "review"
    assert result["method"].startswith("Mamdani")
    assert any(
        rule["rule"] == "high_model_and_balance_mismatch"
        for rule in result["rules"]
    )


def test_balance_mismatch_increases_fuzzy_risk_for_same_inputs() -> None:
    mismatch = fuzzy_risk(probability=0.25, amount=500_000, origin_balance=0)
    covered = fuzzy_risk(probability=0.25, amount=500_000, origin_balance=600_000)

    assert mismatch["score"] > covered["score"]


@pytest.mark.parametrize(
    "probability,amount,balance",
    [(-0.1, 1, 1), (1.1, 1, 1), (0.5, -1, 1), (0.5, 1, -1)],
)
def test_fuzzy_logic_rejects_out_of_range_inputs(
    probability: float, amount: float, balance: float
) -> None:
    with pytest.raises(ValueError):
        fuzzy_risk(probability, amount, balance)
