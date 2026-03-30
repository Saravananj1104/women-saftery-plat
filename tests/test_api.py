"""Integration tests for all Flask API endpoints."""
import sys, os, io, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ["USE_MONGO"] = "false"

import pytest


@pytest.fixture
def client():
    from app import app
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


class TestHealthEndpoint:
    def test_health_ok(self, client):
        r = client.get('/api/health')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["status"] == "ok"
        assert "total_complaints" in data
        assert "timestamp" in data
        assert "ml_model_active" in data

    def test_health_has_model_accuracy(self, client):
        r = client.get('/api/health')
        data = json.loads(r.data)
        # If model is active, accuracy should be present
        if data["ml_model_active"]:
            assert data["model_accuracy_pct"] is not None
            assert data["model_accuracy_pct"] >= 80


class TestSubmitEndpoint:
    def test_submit_text_only(self, client):
        r = client.post('/api/submit', data={"complaint": "A man was following me near the park"})
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["success"] is True
        assert data["anonymous_id"].startswith("ANON-")
        assert 0 <= data["risk_score"] <= 100
        assert data["priority"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    def test_submit_with_location(self, client):
        r = client.post('/api/submit', data={
            "complaint": "Someone harassed me near the metro",
            "latitude": "13.0827", "longitude": "80.2707"
        })
        assert r.status_code == 200
        assert json.loads(r.data)["success"] is True

    def test_submit_with_evidence(self, client):
        fake_image = io.BytesIO(b"PNG fake image data bytes")
        r = client.post('/api/submit', data={
            "complaint": "I was attacked and this is the evidence",
            "evidence": (fake_image, "evidence.jpg")
        }, content_type='multipart/form-data')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["success"] is True
        assert data["evidence_hash"] is not None
        assert len(data["evidence_hash"]) == 64

    def test_submit_empty_complaint(self, client):
        r = client.post('/api/submit', data={"complaint": ""})
        assert r.status_code == 400
        assert "error" in json.loads(r.data)

    def test_submit_critical_complaint(self, client):
        r = client.post('/api/submit', data={
            "complaint": "A man tried to assault and kidnap me with a weapon",
            "latitude": "13.08", "longitude": "80.27"
        })
        data = json.loads(r.data)
        assert data["severity"] in ["high", "critical"]
        assert data["risk_score"] >= 30

    def test_ipc_sections_returned(self, client):
        r = client.post('/api/submit', data={"complaint": "I was stalked for weeks and received threats"})
        data = json.loads(r.data)
        assert len(data["suggested_ipc"]) > 0

    def test_keywords_detected(self, client):
        r = client.post('/api/submit', data={"complaint": "stalking and harassment near the park"})
        data = json.loads(r.data)
        assert len(data["keywords_detected"]) > 0

    def test_ml_model_flag_returned(self, client):
        r = client.post('/api/submit', data={"complaint": "test incident"})
        data = json.loads(r.data)
        assert "ml_model_used" in data


class TestDashboardEndpoints:
    def test_stats_structure(self, client):
        r = client.get('/api/dashboard/stats')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert "total" in data
        assert "by_priority" in data
        assert "by_severity" in data
        assert "avg_risk_score" in data

    def test_complaints_list(self, client):
        client.post('/api/submit', data={"complaint": "Test incident for dashboard"})
        r = client.get('/api/dashboard/complaints?limit=10')
        assert r.status_code == 200
        assert isinstance(json.loads(r.data), list)

    def test_complaints_no_raw_text(self, client):
        client.post('/api/submit', data={"complaint": "Sensitive incident data full text"})
        r = client.get('/api/dashboard/complaints')
        for c in json.loads(r.data):
            assert "complaint_encrypted" not in c
            if c.get("preview"):
                assert len(c["preview"]) <= 65

    def test_hotspots_endpoint(self, client):
        r = client.get('/api/dashboard/hotspots')
        assert r.status_code == 200
        assert isinstance(json.loads(r.data), list)

    def test_threads_endpoint(self, client):
        r = client.get('/api/dashboard/threads')
        assert r.status_code == 200
        assert isinstance(json.loads(r.data), list)

    def test_export_endpoint(self, client):
        r = client.get('/api/dashboard/export')
        assert r.status_code == 200
        assert r.content_type == 'application/json'


class TestSOSEndpoint:
    def test_sos_basic(self, client):
        r = client.post('/api/sos',
            data=json.dumps({"trusted_emails": ["test@example.com"],
                             "latitude": 13.08, "longitude": 80.27,
                             "message": "Need help", "simulate": True}),
            content_type='application/json')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert "sos_id" in data
        assert data["contacts_notified"] == 1

    def test_sos_no_emails(self, client):
        r = client.post('/api/sos',
            data=json.dumps({"trusted_emails": [], "simulate": True}),
            content_type='application/json')
        assert r.status_code == 400

    def test_sos_multiple_contacts(self, client):
        r = client.post('/api/sos',
            data=json.dumps({"trusted_emails": ["a@a.com","b@b.com","c@c.com"], "simulate": True}),
            content_type='application/json')
        assert json.loads(r.data)["contacts_notified"] == 3


class TestDatasetEndpoints:
    def test_dataset_list(self, client):
        r = client.get('/api/dataset/list')
        assert r.status_code == 200
        assert isinstance(json.loads(r.data), list)

    def test_dataset_preview(self, client):
        r = client.get('/api/dataset/preview')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert "total" in data
        assert "rows" in data
        assert data["total"] >= 200  # Must have at least 200 entries

    def test_dataset_stats(self, client):
        r = client.get('/api/dataset/stats')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["total"] >= 200
        assert "by_severity" in data
        for sev in ["critical", "high", "medium", "low"]:
            assert sev in data["by_severity"]

    def test_dataset_download(self, client):
        r = client.get('/api/dataset/download/training_data.csv')
        assert r.status_code == 200

    def test_dataset_download_missing(self, client):
        r = client.get('/api/dataset/download/nonexistent.csv')
        assert r.status_code == 404


class TestModelEndpoints:
    def test_model_info(self, client):
        r = client.get('/api/model/info')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert "ml_model_active" in data
        assert "cv_accuracy_pct" in data

    def test_model_accuracy_above_85(self, client):
        r = client.get('/api/model/info')
        data = json.loads(r.data)
        if data["ml_model_active"]:
            assert data["cv_accuracy_pct"] >= 85, \
                f"Model accuracy {data['cv_accuracy_pct']}% is below 85% target"

    def test_retrain_endpoint(self, client):
        r = client.post('/api/train',
            data=json.dumps({}), content_type='application/json')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["success"] is True
        assert data["accuracy"] >= 80


class TestSeedAndPages:
    def test_index_page(self, client):
        r = client.get('/')
        assert r.status_code == 200
        assert b'SafeVoice' in r.data

    def test_dashboard_page(self, client):
        r = client.get('/dashboard')
        assert r.status_code == 200

    def test_sos_page(self, client):
        r = client.get('/sos')
        assert r.status_code == 200

    def test_dataset_page(self, client):
        r = client.get('/dataset')
        assert r.status_code == 200

    def test_seed_endpoint(self, client):
        r = client.post('/api/seed')
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["seeded"] == 12
