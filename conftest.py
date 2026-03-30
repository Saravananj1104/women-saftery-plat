"""
Pytest configuration and shared fixtures for SafeVoice tests.
"""
import sys
import os

# Ensure project root is on path for all tests
sys.path.insert(0, os.path.dirname(__file__))

# Force in-memory DB for all tests
os.environ["USE_MONGO"] = "false"

import pytest

@pytest.fixture(scope="session")
def app():
    from app import app as flask_app
    flask_app.config["TESTING"] = True
    flask_app.config["WTF_CSRF_ENABLED"] = False
    return flask_app

@pytest.fixture
def client(app):
    with app.test_client() as c:
        yield c

@pytest.fixture(scope="session")
def sample_locations():
    return [
        (13.08, 80.27), (13.081, 80.271), (13.082, 80.272),
        (13.083, 80.273), (13.084, 80.274),
        (13.05, 80.24), (13.051, 80.241), (13.052, 80.242),
        (13.053, 80.243), (13.054, 80.244),
    ]

@pytest.fixture(scope="session")
def sample_complaints():
    return [
        {"anonymous_id": f"TEST{i:03d}", "latitude": 13.08+i*0.001,
         "longitude": 80.27+i*0.001, "timestamp": f"2024-01-01T{10+i}:00:00",
         "text_analysis": {"matched_keywords": ["stalking","harassment"], "severity": "high"}}
        for i in range(5)
    ]
