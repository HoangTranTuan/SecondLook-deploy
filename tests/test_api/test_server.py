"""
Unit tests for Label Guardian API & Findings Parser (T-010).
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from src.api.server import app, store, FindingsStore, Finding


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["loaded_findings_count"] >= 7


def test_get_findings_default_priority_sort(client):
    response = client.get("/api/findings")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 7
    assert data["filtered"] == data["total"]
    
    findings = data["findings"]
    assert len(findings) >= 7
    
    # Verify sorted by aggregate_score descending
    scores = [f["aggregate_score"] for f in findings]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0.99  # Top finding has ~0.991123


def test_filter_by_error_type(client):
    response = client.get("/api/findings?error_type=class_mutation")
    assert response.status_code == 200
    data = response.json()
    for f in data["findings"]:
        assert f["error_type"] == "class_mutation"
    assert data["filtered"] >= 1


def test_filter_by_frame_id(client):
    response = client.get("/api/findings?frame_id=000007")
    assert response.status_code == 200
    data = response.json()
    for f in data["findings"]:
        assert f["frame_id"] == "000007"
    assert data["filtered"] >= 2  # Frame 000007 has 2 findings in sample


def test_get_finding_detail(client):
    # Lookup by numeric index
    response = client.get("/api/findings/0")
    assert response.status_code == 200
    f = response.json()
    assert f["frame_id"] == "000007"
    assert f["original_box"] == [120, 115, 220, 215]
    assert f["suggestion_box"] == [100, 100, 200, 200]
    assert f["details"]["is_matched"] is True

    # Lookup non-existent
    bad_resp = client.get("/api/findings/non_existent_id_12345")
    assert bad_resp.status_code == 404


def test_get_stats(client):
    response = client.get("/api/stats")
    assert response.status_code == 200
    stats = response.json()
    assert stats["total_findings"] >= 7
    assert "box_perturbation" in stats["by_error_type"]
    assert "class_mutation" in stats["by_error_type"]
    assert "spurious_box" in stats["by_error_type"]
    assert "missing_box" in stats["by_error_type"]
    assert stats["high_priority_count"] >= 4  # Scores >= 0.8


def test_submit_review_action(client):
    # Submit Accept on finding-0000
    payload = {
        "action": "accepted",
        "notes": "Verified visually, suggestion box aligns with real vehicle."
    }
    response = client.post("/api/findings/0/review", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["review_status"] == "accepted"
    assert data["review_notes"] == payload["notes"]


def test_frame_image_real_or_svg(client):
    # Frame 000007 exists locally in data/all_images -> should return image/jpeg or image/png
    resp_real = client.get("/api/frames/000007/image")
    assert resp_real.status_code == 200
    assert "image" in resp_real.headers.get("content-type", "")

    # Non-existent frame -> should return simulated SVG placeholder
    resp_mock = client.get("/api/frames/999999/image")
    assert resp_mock.status_code == 200
    assert "image/svg+xml" in resp_mock.headers.get("content-type", "")
    assert b"999999" in resp_mock.content


def test_get_dataset_info(client):
    response = client.get("/api/dataset/info")
    assert response.status_code == 200
    data = response.json()
    assert "path" in data
    assert data["path"] == "data/kitti_clean_split"
    assert "train" in data
    assert "val" in data
    assert data["train"]["images"] >= 3712
    assert data["val"]["images"] >= 3769


def test_upload_json_dataset(client):
    # Upload mock findings
    payload = {
        "filename": "test_upload.json",
        "content": {
            "findings": [
                {
                    "frame_id": "000007",
                    "object_id": "test_obj_1",
                    "error_type": "box_perturbation",
                    "aggregate_score": 0.88,
                    "original_box": [10, 10, 50, 50],
                    "suggestion_box": [15, 15, 55, 55],
                }
            ]
        }
    }
    response = client.post("/api/dataset/upload-json", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "success"
    assert res_data["total_findings"] == 1

    # Verify /api/findings now returns the uploaded item
    findings_resp = client.get("/api/findings")
    assert findings_resp.status_code == 200
    assert findings_resp.json()["total"] == 1
    assert findings_resp.json()["findings"][0]["object_id"] == "test_obj_1"


def test_upload_annotator_json(client):
    import json
    annotator_file = Path(__file__).resolve().parents[2] / "tests" / "json" / "annotator.json"
    assert annotator_file.exists(), "tests/json/annotator.json must exist"

    with open(annotator_file, "r", encoding="utf-8") as f:
        annotator_data = json.load(f)

    # Upload annotator.json format
    payload = {
        "filename": "annotator.json",
        "content": annotator_data
    }
    response = client.post("/api/dataset/upload-json", json=payload)
    assert response.status_code == 200
    res = response.json()
    assert res["status"] == "success"
    assert res["total_findings"] > 0

    # Verify findings are queryable and prioritized
    findings_resp = client.get("/api/findings")
    assert findings_resp.status_code == 200
    data = findings_resp.json()
    assert data["total"] > 0
    # Top finding should have high priority score
    assert data["findings"][0]["aggregate_score"] >= 0.8


