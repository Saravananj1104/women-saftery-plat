"""Multi-modal fusion engine: combines text, location, and evidence scores."""
from models.text_analysis import analyze_text
from models.hotspot import predict_cluster, location_risk_score
from security.hashing import hash_bytes
import datetime

WEIGHTS = {"text": 0.45, "location": 0.35, "evidence": 0.20}

def compute_risk_score(complaint: str, lat: float = None, lng: float = None,
                       evidence_hash: str = None, evidence_bytes: bytes = None) -> dict:
    # --- Text Analysis ---
    text_result = analyze_text(complaint)
    text_score = text_result["severity_score"]

    # --- Location Analysis ---
    location_result = {}
    loc_score = 0.3
    if lat is not None and lng is not None:
        location_result = predict_cluster(lat, lng)
        loc_score = location_risk_score(location_result)

    # --- Evidence Analysis ---
    evidence_result = {}
    ev_score = 0.0
    computed_hash = None
    if evidence_bytes:
        computed_hash = hash_bytes(evidence_bytes)
        ev_score = 0.8
        evidence_result = {"hash": computed_hash, "verified": True, "size_bytes": len(evidence_bytes)}
    elif evidence_hash:
        ev_score = 0.5
        evidence_result = {"hash": evidence_hash, "verified": False}

    # --- Fusion ---
    if lat is None:
        adjusted_weights = {"text": 0.65, "location": 0.0, "evidence": 0.35}
    else:
        adjusted_weights = WEIGHTS

    raw_score = (
        adjusted_weights["text"] * text_score +
        adjusted_weights["location"] * loc_score +
        adjusted_weights["evidence"] * ev_score
    )

    final_score = round(min(raw_score * 100, 100), 2)

    priority = "CRITICAL" if final_score >= 80 else \
               "HIGH"     if final_score >= 60 else \
               "MEDIUM"   if final_score >= 40 else "LOW"

    return {
        "risk_score": final_score,
        "priority": priority,
        "text_analysis": text_result,
        "location_analysis": location_result,
        "evidence_analysis": evidence_result,
        "evidence_hash": computed_hash,
        "weights_used": adjusted_weights,
        "timestamp": datetime.datetime.utcnow().isoformat()
    }
