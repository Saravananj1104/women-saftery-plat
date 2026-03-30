"""
Database layer — MongoDB with in-memory fallback for testing/demo.
"""
import datetime
import uuid
import os

USE_MONGO = os.environ.get("USE_MONGO", "true").lower() == "true"

_store = {
    "complaints": [],
    "sos_events": [],
    "threads": []
}

def _get_mongo():
    try:
        from pymongo import MongoClient
        client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=2000)
        client.server_info()
        return client["womensafety"]
    except Exception:
        return None

_mongo_db = _get_mongo() if USE_MONGO else None

def save_complaint(data: dict) -> str:
    anon_id = "ANON-" + uuid.uuid4().hex[:8].upper()
    data["anonymous_id"] = anon_id
    data["created_at"] = datetime.datetime.utcnow().isoformat()
    if _mongo_db is not None:
        try:
            _mongo_db.complaints.insert_one(data)
            return anon_id
        except Exception:
            pass
    _store["complaints"].append(data)
    return anon_id

def get_all_complaints(limit: int = 200) -> list:
    if _mongo_db is not None:
        try:
            return list(_mongo_db.complaints.find({}, {"_id": 0}).sort("created_at", -1).limit(limit))
        except Exception:
            pass
    return list(reversed(_store["complaints"]))[:limit]

def get_complaint_texts() -> list:
    return [c.get("complaint_preview", "") for c in get_all_complaints()]

def get_complaint_locations() -> list:
    locs = []
    for c in get_all_complaints():
        lat = c.get("latitude"); lng = c.get("longitude")
        if lat is not None and lng is not None:
            locs.append((float(lat), float(lng)))
    return locs

def get_dashboard_stats() -> dict:
    complaints = get_all_complaints()
    total = len(complaints)
    by_priority = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    by_severity = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    scores = []
    for c in complaints:
        p = c.get("priority", "LOW")
        if p in by_priority: by_priority[p] += 1
        s = c.get("severity", "low")
        if s in by_severity: by_severity[s] += 1
        rs = c.get("risk_score")
        if rs is not None: scores.append(float(rs))
    daily = {}
    for c in complaints:
        ts = c.get("created_at", "")[:10]
        if ts: daily[ts] = daily.get(ts, 0) + 1
    return {
        "total": total,
        "by_priority": by_priority,
        "by_severity": by_severity,
        "avg_risk_score": round(sum(scores)/len(scores), 1) if scores else 0,
        "daily_trend": daily,
        "mongo_connected": _mongo_db is not None
    }

def save_sos(data: dict):
    if _mongo_db is not None:
        try:
            _mongo_db.sos_events.insert_one(data)
            return
        except Exception:
            pass
    _store["sos_events"].append(data)

def get_sos_events(limit: int = 50) -> list:
    if _mongo_db is not None:
        try:
            return list(_mongo_db.sos_events.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit))
        except Exception:
            pass
    return list(reversed(_store["sos_events"]))[:limit]
