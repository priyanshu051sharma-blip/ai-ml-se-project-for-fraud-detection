from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import joblib
import pytest
import requests
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import api
from src.preprocessing import (
    FeatureEngineer,
    make_dense_preprocessor,
    make_preprocessor,
)


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    training = pd.DataFrame(
        {
            "step": list(range(1, 41)),
            "type": ["PAYMENT", "TRANSFER"] * 20,
            "amount": [10.0, 1000.0] * 20,
            "oldbalanceOrg": [100.0, 0.0] * 20,
            "oldbalanceDest": [0.0, 10.0] * 20,
        }
    )
    labels = [0, 1] * 20
    model = Pipeline(
        [
            ("features", FeatureEngineer()),
            ("preprocessor", make_preprocessor()),
            ("classifier", LogisticRegression(max_iter=200)),
        ]
    ).fit(training, labels)
    monkeypatch.setattr(
        api,
        "_bundle",
        {
            "pipeline": model,
            "metadata": {
                "model_version": "test-model",
                "model_type": "synthetic test classifier",
                "threshold_selection": {"validation_threshold": 0.0},
                "test_metrics": {"pr_auc": 0.5},
                "sample_size_warning": "Synthetic unit-test artifact.",
            },
        },
    )
    model_path = tmp_path / "model.joblib"
    joblib.dump(api._bundle, model_path)
    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    monkeypatch.setattr(api, "_bundle", None)
    monkeypatch.setattr(api, "_bundle_mtime_ns", None)
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(
        api,
        "_simulator_state",
        {
            "running": False,
            "interval_seconds": 3,
            "last_error": None,
            "last_stop_reason": None,
            "last_alert_transaction_id": None,
            "review_demo_pending": False,
        },
    )
    monkeypatch.setattr(api, "_simulator_task", None)
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    with TestClient(api.app) as test_client:
        yield test_client


def transaction_payload() -> dict:
    return {
        "step": 100,
        "type": "TRANSFER",
        "amount": 1000.0,
        "oldbalanceOrg": 0.0,
        "oldbalanceDest": 10.0,
        "nameOrig": "private-origin",
    }


def test_prediction_creates_alert_and_persists_no_account_ids(client: TestClient):
    result = client.post("/api/predict", json=transaction_payload())

    assert result.status_code == 200
    data = result.json()
    assert data["prediction"] == "review"
    assert 0 <= data["fuzzy"]["score"] <= 1
    assert data["fuzzy"]["method"].startswith("Mamdani")
    assert data["alert_id"] is not None
    assert data["explanation"]["method"].startswith("Exact additive")
    assert data["explanation"]["fraud_probability_from_explanation"] == pytest.approx(
        data["fraud_probability"], abs=1e-6
    )
    assert data["assessment"]["decision"] == "review"
    workflow = data["agent_workflow"]
    assert workflow["decision"] == "review_signal"
    assert len(workflow["agents"]) == 4
    assert workflow["alert"] == {
        "created": True,
        "alert_id": data["alert_id"],
        "status": "open",
    }
    assert workflow["agents"][-1]["forecastability"] == "not_estimable_from_single_transaction"
    assert all(not action["automated"] for action in workflow["recommended_actions"])
    assert "not another probability" in workflow["decision_boundary"]
    assert workflow["agents"][2]["citations"]
    assert data["assessment"]["probability"] >= data["assessment"]["threshold"]
    assert data["assessment"]["rbi_guidance"]["model_threshold_note"].startswith(
        "The threshold shown here was selected"
    )
    facts = {
        fact["label"]: fact["value"]
        for fact in data["assessment"]["transaction_facts"]
    }
    assert facts["Destination balance before transaction"] == 10.0
    assert facts["Amount relative to destination balance"] == 100.0
    assert "zero balance" in facts["Amount relative to origin balance"]
    assert "not causation" in data["assessment"]["factor_note"]
    transaction = client.get("/api/transactions").json()[0]
    assert "nameOrig" not in transaction["payload"]
    assert transaction["source"] == "manual"
    assert transaction["fuzzy_score"] == pytest.approx(data["fuzzy"]["score"])
    detail = client.get(f"/api/transactions/{data['transaction_id']}")
    assert detail.status_code == 200
    assert "nameOrig" not in detail.json()["payload"]
    assert detail.json()["explanation"]["fraud_probability_from_explanation"] == pytest.approx(
        data["fraud_probability"], abs=1e-6
    )
    assert detail.json()["assessment"]["source_label"] == "Manually submitted"
    assert detail.json()["agent_workflow"]["decision"] == "review_signal"


def test_alert_case_notes_resolution_and_audit(client: TestClient):
    scored = client.post("/api/predict", json=transaction_payload()).json()
    case = client.post(f"/api/cases/{scored['alert_id']}")
    assert case.status_code == 200
    case_id = case.json()["id"]
    repeated_case = client.post(f"/api/cases/{scored['alert_id']}")
    assert repeated_case.json()["id"] == case_id
    assert client.post(
        f"/api/cases/{case_id}/notes", json={"note": "Reviewed transaction context."}
    ).status_code == 200
    resolved = client.post(
        f"/api/cases/{case_id}/resolve", json={"resolution": "Escalated for review."}
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"
    assert {event["action"] for event in client.get("/api/audit").json()} >= {
        "transaction_scored",
        "case_opened",
        "case_note_added",
        "case_resolved",
    }
    details = client.get(f"/api/cases/{case_id}")
    assert details.status_code == 200
    assert details.json()["status"] == "resolved"
    assert len(details.json()["notes"]) == 1
    assert details.json()["threshold"] == scored["decision_threshold"]
    assert details.json()["source"] == "manual"
    assert details.json()["assessment"]["review_checklist"]
    assert details.json()["explanation"]["feature_contributions"]
    assert details.json()["agent_workflow"]["alert"]["alert_id"] == scored["alert_id"]


def test_document_retrieval_cites_source_and_refuses_without_evidence(client: TestClient):
    no_evidence = client.post(
        "/api/investigate", json={"question": "xylophonium borborygmus"}
    ).json()
    assert no_evidence["evidence"] == []
    assert "cannot provide" in no_evidence["answer"]

    client.post(
        "/api/documents",
        json={
            "source": "Approved review policy",
            "content": (
                "Review orchid transfers with additional account context before escalation. "
                "Document the source of evidence and keep a human investigator involved."
            ),
        },
    )
    result = client.post(
        "/api/investigate", json={"question": "How should orchid transfers be reviewed?"}
    ).json()
    assert result["evidence"]
    assert result["evidence"][0]["source"] == "Approved review policy"
    assert result["llm_used"] is False
    assert result["retrieval_method"] == "local TF-IDF"


def test_startup_seeds_sample_rag_playbook(client: TestClient):
    documents = api.read_database(
        "SELECT source, content FROM documents WHERE source LIKE 'Sentinel sample%'"
    )
    assert documents
    assert "illustrative" in documents[0]["content"]
    assert "Example A: transfer with a balance shortfall" in documents[0]["content"]


def test_investigator_returns_transaction_explanation(client: TestClient):
    prediction = client.post("/api/predict", json=transaction_payload()).json()
    result = client.post(
        "/api/investigate",
        json={
            "question": "Explain the risk assessment and what I should verify.",
            "transaction_id": prediction["transaction_id"],
        },
    )

    assert result.status_code == 200
    transaction = result.json()["prediction"]
    assert transaction["prediction_label"] == "review"
    assert transaction["explanation"]["feature_contributions"]
    assert transaction["fuzzy"]["method"].startswith("Mamdani")
    assert transaction["assessment"]["rbi_guidance"]["alignment"]


def test_demo_review_batch_only_persists_model_threshold_crossings(client: TestClient):
    first_batch = client.post("/api/demo/review-cases", json={"count": 5})

    assert first_batch.status_code == 200
    first = first_batch.json()
    assert first["created"] == 5
    assert all(item["prediction"] == "review" for item in first["transactions"])
    assert all(item["source"] == "demo_review" for item in first["transactions"])

    second_batch = client.post("/api/demo/review-cases", json={"count": 5}).json()
    first_ids = {item["transaction_id"] for item in first["transactions"]}
    assert second_batch["created"] == 5
    assert first_ids.isdisjoint(
        item["transaction_id"] for item in second_batch["transactions"]
    )
    assert client.get("/api/transactions?decision=review&limit=20").json()


def test_investigator_explains_demo_signal_and_limits(client: TestClient):
    example = client.post("/api/demo/review-cases", json={"count": 1}).json()
    transaction_id = example["transactions"][0]["transaction_id"]

    result = client.post(
        "/api/investigate",
        json={
            "question": "Why was this flagged, and what should I verify?",
            "transaction_id": transaction_id,
        },
    )

    assert result.status_code == 200
    answer = result.json()["answer"]
    assert "Model assessment:" in answer
    assert "Leading model contributions:" in answer
    assert "not customer activity" in answer
    assert "not proof of fraud" in answer
    assert "[Source " in answer
    assert result.json()["prediction"]["agent_workflow"]["agents"]


def test_simulator_stops_after_model_review_signal(client: TestClient, monkeypatch):
    def flagged_result(*args, **kwargs):
        return {"prediction": "review", "transaction_id": 77}

    monkeypatch.setattr(api, "score_transaction", flagged_result)
    started = client.post("/api/simulator/start", json={"interval_seconds": 1})
    assert started.json()["running"] is True

    deadline = time.monotonic() + 3
    status = started.json()
    while time.monotonic() < deadline:
        time.sleep(0.05)
        status = client.get("/api/live/status").json()
        if not status["running"]:
            break

    assert status["running"] is False
    assert status["last_alert_transaction_id"] == 77
    assert "not a confirmed fraud" in status["last_stop_reason"]


def test_rag_reports_local_llm_failure_without_claiming_generation(
    client: TestClient, monkeypatch
):
    monkeypatch.setenv("USE_OLLAMA", "true")
    monkeypatch.setenv("OLLAMA_URL", "http://localhost:11434/api/generate")

    client.post(
        "/api/documents",
        json={
            "source": "Approved transfer policy",
            "content": "Review transfer transactions against the approved policy before escalation.",
        },
    )

    def fail_local_generation(*args, **kwargs):
        raise requests.ConnectionError("local Ollama unavailable")

    monkeypatch.setattr(api.requests, "post", fail_local_generation)
    result = client.post(
        "/api/investigate", json={"question": "How should transfer transactions be reviewed?"}
    ).json()

    assert result["evidence"]
    assert result["llm_used"] is False
    assert "Ollama summary failed" in result["llm_error"]
    assert result["retrieval_method"] == "local TF-IDF"


def test_live_demo_simulator_creates_labeled_scored_transactions(client: TestClient):
    started = client.post("/api/simulator/start", json={"interval_seconds": 1})
    assert started.status_code == 200
    assert started.json()["running"] is True
    assert "synthetic demonstration feed" in started.json()["feed"]

    time.sleep(1.2)
    rows = client.get("/api/transactions?limit=10").json()
    simulated = [row for row in rows if row["source"] == "simulated"]
    assert simulated
    assert simulated[0]["fuzzy_score"] is not None
    assert "nameOrig" not in simulated[0]["payload"]

    stopped = client.post("/api/simulator/stop")
    assert stopped.status_code == 200
    assert stopped.json()["running"] is False


def test_simulator_rejects_invalid_intervals(client: TestClient):
    assert client.post("/api/simulator/start", json={"interval_seconds": 0}).status_code == 422
    assert client.post("/api/simulator/start", json={"interval_seconds": 31}).status_code == 422


def test_intelligence_status_reports_local_retrieval_and_llm_setting(
    client: TestClient, monkeypatch
):
    monkeypatch.delenv("USE_OLLAMA", raising=False)
    status = client.get("/api/intelligence/status")
    assert status.status_code == 200
    assert status.json()["retrieval"].startswith("local TF-IDF")
    assert status.json()["llm_enabled"] is False


def test_prediction_rejects_untrusted_target_field(client: TestClient):
    payload = transaction_payload()
    payload["isFraud"] = 1
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_hist_gradient_model_supports_prediction_and_non_additive_explanations(
    client: TestClient, monkeypatch
):
    training = pd.DataFrame(
        {
            "step": list(range(1, 41)),
            "type": ["PAYMENT", "TRANSFER"] * 20,
            "amount": [10.0, 1000.0] * 20,
            "oldbalanceOrg": [100.0, 0.0] * 20,
            "oldbalanceDest": [0.0, 10.0] * 20,
        }
    )
    pipeline = Pipeline(
        [
            ("features", FeatureEngineer()),
            ("preprocessor", make_dense_preprocessor()),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=5,
                    max_leaf_nodes=3,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    ).fit(training, [0, 1] * 20)
    reference = {
        "step": 20.5,
        "type": "PAYMENT",
        "amount": 505.0,
        "oldbalanceOrg": 50.0,
        "oldbalanceDest": 5.0,
    }
    bundle = {
        "pipeline": pipeline,
        "metadata": {
            "model_version": "test-hist-model",
            "model_type": "HistGradientBoosting",
            "threshold_selection": {"validation_threshold": 0.5},
            "test_metrics": {"pr_auc": 0.5},
            "sample_size_warning": "Synthetic unit-test artifact.",
            "features": list(reference),
            "explanation_reference": reference,
            "feature_importance": {
                "method": "Validation permutation importance (PR-AUC decrease)",
                "features": [{"feature": "amount", "importance": 0.1}],
            },
        },
    }
    monkeypatch.setattr(api, "_bundle", bundle)
    monkeypatch.setattr(
        api, "_bundle_mtime_ns", api.MODEL_PATH.stat().st_mtime_ns
    )

    scored = client.post("/api/predict", json=transaction_payload())
    assert scored.status_code == 200
    result = scored.json()
    assert result["model_version"] == "test-hist-model"
    assert result["explanation"]["reconstructs_prediction"] is False
    assert result["explanation"]["fraud_probability_from_explanation"] == pytest.approx(
        result["fraud_probability"]
    )
    assert "non-additive" in result["explanation"]["interpretation_note"]
    detail = client.get(f"/api/transactions/{result['transaction_id']}")
    assert detail.status_code == 200
    assert detail.json()["explanation"]["reconstructs_prediction"] is False
    assert client.get("/api/model/importance").json()["method"].startswith(
        "Validation permutation"
    )


def test_model_reports_and_importances_are_live(client: TestClient):
    model = client.get("/api/model").json()
    importance = client.get("/api/model/importance").json()
    report = client.get("/api/reports").json()
    assert model["model_version"] == "test-model"
    assert importance["features"]
    assert report["model"]["model_version"] == "test-model"
    evaluation_file = client.get("/api/reports/file/model_evaluation.json")
    assert evaluation_file.status_code == 200
    assert 'filename="model_evaluation.json"' in evaluation_file.headers["content-disposition"]
    assert client.get("/api/reports/file/../../.env").status_code == 404


def test_api_key_protects_workspace_data(client: TestClient, monkeypatch):
    monkeypatch.setenv("FRAUD_API_KEY", "test-key")

    assert client.get("/api/model").status_code == 401
    assert client.get("/api/model", headers={"X-API-Key": "test-key"}).status_code == 200
    assert client.get("/api/health").status_code == 200


def test_progressive_web_app_assets_and_worker_headers(client: TestClient):
    page = client.get("/")
    assert page.status_code == 200
    assert 'rel="manifest"' in page.text
    assert 'id="view-picker"' in page.text
    assert 'data-view-choice="desktop"' in page.text
    assert 'data-view-choice="mobile"' in page.text
    assert 'data-page="agent-lab"' in page.text
    assert '/static/app.js?v=18' in page.text
    manifest = client.get("/static/manifest.webmanifest")
    assert manifest.status_code == 200
    assert "standalone" in manifest.text
    worker = client.get("/service-worker.js")
    assert worker.status_code == 200
    assert worker.headers["service-worker-allowed"] == "/"
    assert "sentinel-shell-v18" in worker.text
    assert "/static/view-mode.css" in worker.text
    assert "/static/readability.css" in worker.text
    assert client.get("/offline").status_code == 200


def test_api_reloads_model_when_artifact_changes(client: TestClient, tmp_path: Path):
    first = client.get("/api/model").json()
    artifact_path = api.MODEL_PATH
    replacement = {
        "pipeline": api.get_bundle()["pipeline"],
        "metadata": {
            **api.get_bundle()["metadata"],
            "model_version": "replacement-test-model",
        },
    }
    replacement_path = tmp_path / "replacement.joblib"
    joblib.dump(replacement, replacement_path)
    replacement_path.replace(artifact_path)
    assert first["model_version"] == "test-model"
    assert client.get("/api/model").json()["model_version"] == "replacement-test-model"
