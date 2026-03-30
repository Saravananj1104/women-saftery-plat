"""K-Means clustering for crime hotspot detection — with model persistence.

FIX: Previous version held KMeans model in memory only — lost on restart.
Now persists model to disk with joblib so hotspot data survives restarts.
"""
import os
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

MIN_SAMPLES_FOR_KMEANS = 5
MAX_CLUSTERS           = 8
_MODEL_DIR             = os.path.join(os.path.dirname(__file__), "..", "ml_models")
_HOTSPOT_MODEL_PATH    = os.path.join(_MODEL_DIR, "hotspot_kmeans.joblib")
_HOTSPOT_SCALER_PATH   = os.path.join(_MODEL_DIR, "hotspot_scaler.joblib")
_HOTSPOT_DATA_PATH     = os.path.join(_MODEL_DIR, "hotspot_data.joblib")

_kmeans_model   = None
_scaler         = StandardScaler()
_location_data  = []


def _load_persisted():
    global _kmeans_model, _scaler, _location_data
    os.makedirs(_MODEL_DIR, exist_ok=True)
    try:
        if (os.path.exists(_HOTSPOT_MODEL_PATH) and
                os.path.exists(_HOTSPOT_SCALER_PATH) and
                os.path.exists(_HOTSPOT_DATA_PATH)):
            _kmeans_model  = joblib.load(_HOTSPOT_MODEL_PATH)
            _scaler        = joblib.load(_HOTSPOT_SCALER_PATH)
            _location_data = joblib.load(_HOTSPOT_DATA_PATH)
    except Exception:
        _kmeans_model  = None
        _scaler        = StandardScaler()
        _location_data = []


def _save_persisted():
    os.makedirs(_MODEL_DIR, exist_ok=True)
    try:
        joblib.dump(_kmeans_model,   _HOTSPOT_MODEL_PATH)
        joblib.dump(_scaler,         _HOTSPOT_SCALER_PATH)
        joblib.dump(_location_data,  _HOTSPOT_DATA_PATH)
    except Exception:
        pass


def predict_cluster(lat: float, lng: float) -> dict:
    global _kmeans_model, _scaler, _location_data
    if _kmeans_model is None:
        _load_persisted()
    if _kmeans_model is None or len(_location_data) < MIN_SAMPLES_FOR_KMEANS:
        return {"cluster_id": -1, "hotspot": False, "cluster_size": 0, "risk_zone": "unknown"}
    try:
        point      = _scaler.transform([[lat, lng]])
        cluster_id = int(_kmeans_model.predict(point)[0])
        labels     = _kmeans_model.labels_
        cluster_size = int(np.sum(labels == cluster_id))
        hotspot    = cluster_size >= 3
        risk_zone  = "high" if cluster_size >= 5 else "medium" if cluster_size >= 3 else "low"
        return {"cluster_id": cluster_id, "hotspot": hotspot,
                "cluster_size": cluster_size, "risk_zone": risk_zone}
    except Exception:
        return {"cluster_id": -1, "hotspot": False, "cluster_size": 0, "risk_zone": "unknown"}


def update_model(locations: list) -> dict:
    global _kmeans_model, _scaler, _location_data
    if len(locations) < MIN_SAMPLES_FOR_KMEANS:
        return {"status": "insufficient_data", "count": len(locations)}
    _location_data = locations
    coords    = np.array([[loc[0], loc[1]] for loc in locations])
    scaled    = _scaler.fit_transform(coords)
    n_clusters = max(2, min(MAX_CLUSTERS, len(locations) // 2))
    _kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    _kmeans_model.fit(scaled)
    _save_persisted()
    labels   = _kmeans_model.labels_
    centers  = _scaler.inverse_transform(_kmeans_model.cluster_centers_)
    hotspots = []
    for i in range(n_clusters):
        size = int(np.sum(labels == i))
        hotspots.append({
            "cluster_id": i,
            "center": {"lat": float(centers[i][0]), "lng": float(centers[i][1])},
            "size":   size,
            "risk":   "high" if size >= 5 else "medium" if size >= 3 else "low",
        })
    return {"status": "updated", "clusters": hotspots, "total_points": len(locations)}


def get_hotspots() -> list:
    global _kmeans_model, _location_data
    if _kmeans_model is None:
        _load_persisted()
    if _kmeans_model is None or len(_location_data) < MIN_SAMPLES_FOR_KMEANS:
        return []
    return update_model(_location_data).get("clusters", [])


def location_risk_score(cluster_info: dict) -> float:
    if not cluster_info or cluster_info.get("cluster_id") == -1:
        return 0.3
    size = cluster_info.get("cluster_size", 0)
    if size >= 5: return 1.0
    if size >= 3: return 0.7
    if size >= 1: return 0.4
    return 0.2


_load_persisted()
