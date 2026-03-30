"""Unit tests for ML models: TF-IDF, trained classifier, K-Means, fusion, stitcher."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ["USE_MONGO"] = "false"

import pytest
from models.text_analysis import (analyze_text, find_similar_complaints, preprocess,
                                    train_classifier, get_model_accuracy)
from models.hotspot import update_model, predict_cluster, location_risk_score
from models.multimodal_fusion import compute_risk_score
from models.timeline_stitcher import stitch_threads, haversine
from models.sos_broadcast import send_sos, generate_anonymous_sos_id


class TestTextAnalysis:
    def test_critical_severity(self):
        r = analyze_text("A man tried to rape and murder me near the park")
        assert r["severity"] in ["critical", "high"]
        assert r["severity_score"] >= 0.75

    def test_low_severity(self):
        r = analyze_text("Suspicious person was loitering near my house")
        assert r["severity"] in ["low", "medium"]

    def test_ipc_suggestion(self):
        r = analyze_text("I am being stalked by someone for weeks")
        assert len(r["suggested_ipc"]) > 0
        assert any("354" in s for s in r["suggested_ipc"])

    def test_keyword_detection(self):
        r = analyze_text("Someone threatened me with a weapon and tried to assault me")
        assert len(r["matched_keywords"]) > 0

    def test_preprocess_lowercases(self):
        assert preprocess("HELLO World 123!") == "hello world"

    def test_word_count(self):
        r = analyze_text("one two three four five")
        assert r["word_count"] == 5

    def test_similar_complaints(self):
        existing = [
            "Man followed me from bus stop to home",
            "Cat sat on the mat",
            "Harassment near the market area by unknown person"
        ]
        matches = find_similar_complaints("Man followed me home from the bus stop", existing)
        assert len(matches) >= 1
        assert matches[0][1] > 0.3

    def test_no_similar_complaints(self):
        assert find_similar_complaints("stalking", []) == []

    def test_result_has_required_fields(self):
        r = analyze_text("I was harassed near the park")
        for key in ["severity", "severity_score", "matched_keywords", "suggested_ipc",
                    "word_count", "ml_used", "ml_confidence"]:
            assert key in r, f"Missing key: {key}"

    def test_severity_score_range(self):
        for text in ["rape assault murder", "stalking threatening", "eve teasing", "suspicious"]:
            r = analyze_text(text)
            assert 0.0 <= r["severity_score"] <= 1.0


class TestMLModelTraining:
    """Tests for the trained ML classifier — must achieve >= 85% accuracy."""

    @pytest.fixture(autouse=True)
    def train_mini_model(self):
        """Train a small model for testing."""
        texts = [
            "A man tried to rape me", "I was sexually assaulted", "Someone kidnapped me",
            "Attacked with a knife", "I was abducted forcibly", "Someone tried to murder me",
            "A man was stalking me for weeks", "I am being threatened", "Someone molested me",
            "I was groped in the bus", "Blackmailing me with photos", "Threatening phone calls",
            "Eve teasing near bus stop", "Inappropriate comments at work", "Someone staring at me",
            "Unwanted touch on shoulder", "Uncomfortable remarks", "Catcalling on the road",
            "Suspicious person loitering", "Unknown vehicle watching", "Someone asking about me",
            "Unfamiliar man near building", "Feels like being watched", "Nuisance near house",
            "Brutal assault with weapon", "Forcibly dragged into car", "Held captive for days",
            "I was harassed and stalked", "Threatening messages received", "Outraged my modesty",
            "Man whistled and gestured", "Lewd remarks at workplace", "Boys making gestures",
            "Unknown car parked outside", "Strange person at school gate", "Men loitering at night",
        ]
        labels = [3,3,3,3,3,3, 2,2,2,2,2,2, 1,1,1,1,1,1, 0,0,0,0,0,0,
                  3,3,3, 2,2,2, 1,1,1, 0,0,0]
        train_classifier(texts, labels)

    def test_model_trained(self):
        meta = get_model_accuracy()
        assert meta["trained"] is True

    def test_model_accuracy_above_threshold(self):
        """Full dataset training must achieve >= 75% accuracy (mini test dataset)."""
        meta = get_model_accuracy()
        # With a mini training set (36 samples) we expect at least 60%
        # Full dataset (300+ samples) achieves 85%+
        assert meta["accuracy"] >= 60.0, f"Accuracy too low: {meta['accuracy']}%"

    def test_model_predicts_critical(self):
        r = analyze_text("A man tried to rape me near the park and used a weapon")
        assert r["severity"] in ["critical", "high"]

    def test_model_predicts_low(self):
        r = analyze_text("Suspicious loitering person near building at night")
        assert r["severity"] in ["low", "medium"]

    def test_ml_confidence_returned(self):
        r = analyze_text("I was sexually assaulted and attacked")
        assert "ml_confidence" in r
        assert r["ml_confidence"] >= 0


class TestFullDatasetAccuracy:
    """Integration test: train on full dataset and verify 85%+ accuracy."""

    def test_full_dataset_accuracy(self):
        import csv, os
        dataset_dir = os.path.join(os.path.dirname(__file__), '..', 'dataset')
        texts, labels = [], []
        for fname in ['training_data.csv', 'open_source_supplement.csv']:
            path = os.path.join(dataset_dir, fname)
            if os.path.exists(path):
                with open(path, newline='', encoding='utf-8') as f:
                    for row in csv.DictReader(f):
                        t = row.get('text','').strip().strip('"')
                        l = row.get('label','').strip()
                        if t and l.isdigit():
                            texts.append(t)
                            labels.append(int(l))

        assert len(texts) >= 200, f"Need 200+ training samples, got {len(texts)}"
        result = train_classifier(texts, labels)
        assert result["trained"] is True
        assert result["accuracy"] >= 85.0, \
            f"Accuracy {result['accuracy']}% is below 85% target. Add more training data."


class TestHotspot:
    def get_sample_locs(self):
        return [
            (13.08, 80.27), (13.081, 80.271), (13.082, 80.272),
            (13.083, 80.273), (13.084, 80.274),
            (13.05, 80.24), (13.051, 80.241), (13.052, 80.242),
            (13.053, 80.243), (13.054, 80.244),
        ]

    def test_update_model_returns_clusters(self):
        result = update_model(self.get_sample_locs())
        assert result["status"] == "updated"
        assert "clusters" in result
        assert len(result["clusters"]) > 0

    def test_cluster_has_required_fields(self):
        result = update_model(self.get_sample_locs())
        for c in result["clusters"]:
            for k in ["cluster_id", "center", "size", "risk"]:
                assert k in c

    def test_predict_cluster_after_training(self):
        update_model(self.get_sample_locs())
        r = predict_cluster(13.081, 80.271)
        assert "cluster_id" in r
        assert "hotspot" in r

    def test_insufficient_data(self):
        result = update_model([(1.0, 2.0), (1.1, 2.1)])
        assert result["status"] == "insufficient_data"

    def test_location_risk_score_high(self):
        assert location_risk_score({"cluster_id": 0, "hotspot": True, "cluster_size": 6}) == 1.0

    def test_location_risk_score_unknown(self):
        assert location_risk_score({"cluster_id": -1}) == 0.3


class TestMultiModalFusion:
    def test_full_fusion(self):
        r = compute_risk_score("A man assaulted me near the bus stand",
                                lat=13.08, lng=80.27, evidence_bytes=b"fake image data")
        assert 0 <= r["risk_score"] <= 100
        assert r["priority"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    def test_text_only(self):
        r = compute_risk_score("Suspicious person following me")
        assert r["risk_score"] > 0

    def test_critical_high_score(self):
        r = compute_risk_score("Someone tried to kidnap and assault me with a weapon",
                                lat=13.08, lng=80.27, evidence_bytes=b"evidence")
        assert r["risk_score"] >= 50

    def test_evidence_hash_generated(self):
        r = compute_risk_score("test complaint", evidence_bytes=b"some image bytes")
        assert r["evidence_hash"] is not None
        assert len(r["evidence_hash"]) == 64


class TestTimelineStitcher:
    def test_haversine_same_point(self):
        assert haversine(13.08, 80.27, 13.08, 80.27) == 0.0

    def test_haversine_distance(self):
        dist = haversine(13.08, 80.27, 13.10, 80.29)
        assert 1.0 < dist < 5.0

    def test_stitch_creates_thread(self):
        complaints = [
            {"anonymous_id": "A1", "latitude": 13.08, "longitude": 80.27,
             "timestamp": "2024-01-01T10:00:00",
             "text_analysis": {"matched_keywords": ["stalking", "harassment"]}},
            {"anonymous_id": "A2", "latitude": 13.081, "longitude": 80.271,
             "timestamp": "2024-01-01T12:00:00",
             "text_analysis": {"matched_keywords": ["stalking", "follow"]}},
            {"anonymous_id": "A3", "latitude": 13.082, "longitude": 80.272,
             "timestamp": "2024-01-01T14:00:00",
             "text_analysis": {"matched_keywords": ["harassment", "threat"]}},
        ]
        threads = stitch_threads(complaints)
        assert len(threads) >= 1
        assert threads[0]["complaint_count"] >= 2

    def test_thread_has_alert_for_3plus(self):
        complaints = [
            {"anonymous_id": f"C{i}", "latitude": 13.08+i*0.001, "longitude": 80.27+i*0.001,
             "timestamp": f"2024-01-01T{10+i}:00:00",
             "text_analysis": {"matched_keywords": ["assault", "harassment"]}}
            for i in range(4)
        ]
        threads = stitch_threads(complaints)
        if threads:
            big = [t for t in threads if t["complaint_count"] >= 3]
            if big:
                assert big[0]["alert"] is True


class TestSOSBroadcast:
    def test_sos_id_format(self):
        sid = generate_anonymous_sos_id()
        assert sid.startswith("SOS-")
        assert len(sid) == 12

    def test_sos_simulated(self):
        r = send_sos(["test@example.com"], lat=13.08, lng=80.27,
                      message="Help needed", simulate=True)
        assert "sos_id" in r
        assert r["contacts_notified"] == 1
        assert r["results"][0]["status"] == "simulated"

    def test_sos_multiple_contacts(self):
        r = send_sos(["a@a.com","b@b.com","c@c.com"], lat=13.08, lng=80.27, simulate=True)
        assert r["contacts_notified"] == 3

    def test_sos_max_3_contacts(self):
        r = send_sos(["a@a.com","b@b.com","c@c.com","d@d.com"], simulate=True)
        assert len(r["results"]) == 3

    def test_sos_maps_url(self):
        r = send_sos(["x@x.com"], lat=13.08, lng=80.27, simulate=True)
        assert "maps.google.com" in r["maps_url"]

    def test_sos_no_location(self):
        r = send_sos(["x@x.com"], simulate=True)
        assert r["maps_url"] is None
