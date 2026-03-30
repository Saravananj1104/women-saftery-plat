"""
Complaint Timeline Stitcher:
Links multiple anonymous reports from the same area/time window
into a 'crime thread' — detects serial patterns across unconnected users.
"""
import datetime
import math
from collections import defaultdict

DISTANCE_THRESHOLD_KM = 2.0
TIME_WINDOW_HOURS = 48
MIN_THREAD_SIZE = 2

def haversine(lat1, lon1, lat2, lon2) -> float:
    R = 6371
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

def _complaints_are_related(c1: dict, c2: dict) -> bool:
    """Check if two complaints are geographically and temporally close."""
    # Location check
    lat1 = c1.get("latitude"); lon1 = c1.get("longitude")
    lat2 = c2.get("latitude"); lon2 = c2.get("longitude")

    location_close = False
    if all(v is not None for v in [lat1, lon1, lat2, lon2]):
        dist = haversine(lat1, lon1, lat2, lon2)
        location_close = dist <= DISTANCE_THRESHOLD_KM
    else:
        location_close = True  # No location data — don't exclude

    # Time check
    t1 = c1.get("timestamp"); t2 = c2.get("timestamp")
    time_close = False
    if t1 and t2:
        if isinstance(t1, str): t1 = datetime.datetime.fromisoformat(t1)
        if isinstance(t2, str): t2 = datetime.datetime.fromisoformat(t2)
        diff = abs((t1 - t2).total_seconds()) / 3600
        time_close = diff <= TIME_WINDOW_HOURS
    else:
        time_close = True

    # Keyword overlap check
    kw1 = set(c1.get("text_analysis", {}).get("matched_keywords", []))
    kw2 = set(c2.get("text_analysis", {}).get("matched_keywords", []))
    keyword_overlap = len(kw1 & kw2) > 0 if kw1 and kw2 else False

    return location_close and time_close and (keyword_overlap or (location_close and time_close))

def stitch_threads(complaints: list) -> list:
    """
    Given a list of complaint dicts, group them into crime threads.
    Returns list of thread dicts with metadata.
    """
    n = len(complaints)
    if n < MIN_THREAD_SIZE:
        return []

    # Union-Find
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        parent[find(x)] = find(y)

    for i in range(n):
        for j in range(i+1, n):
            if _complaints_are_related(complaints[i], complaints[j]):
                union(i, j)

    # Group by root
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    threads = []
    for root, indices in groups.items():
        if len(indices) < MIN_THREAD_SIZE:
            continue

        group_complaints = [complaints[i] for i in indices]
        severities = [c.get("text_analysis", {}).get("severity", "low") for c in group_complaints]
        sev_order = {"critical": 4, "high": 3, "medium": 2, "low": 1}
        max_sev = max(severities, key=lambda s: sev_order.get(s, 0))

        all_keywords = []
        for c in group_complaints:
            all_keywords.extend(c.get("text_analysis", {}).get("matched_keywords", []))

        # Find geographic center
        lats = [c["latitude"] for c in group_complaints if c.get("latitude")]
        lngs = [c["longitude"] for c in group_complaints if c.get("longitude")]
        center = {
            "lat": sum(lats)/len(lats) if lats else None,
            "lng": sum(lngs)/len(lngs) if lngs else None
        }

        # Time span
        timestamps = []
        for c in group_complaints:
            ts = c.get("timestamp")
            if ts:
                if isinstance(ts, str): ts = datetime.datetime.fromisoformat(ts)
                timestamps.append(ts)

        time_span_hours = None
        if len(timestamps) >= 2:
            time_span_hours = round(abs((max(timestamps) - min(timestamps)).total_seconds() / 3600), 1)

        thread_id = f"THREAD-{root:04d}"
        threads.append({
            "thread_id": thread_id,
            "complaint_ids": [complaints[i].get("anonymous_id", f"C{i}") for i in indices],
            "complaint_count": len(indices),
            "max_severity": max_sev,
            "common_keywords": list(set(all_keywords))[:8],
            "geographic_center": center,
            "time_span_hours": time_span_hours,
            "alert": len(indices) >= 3,
            "alert_message": f"SERIAL PATTERN DETECTED: {len(indices)} linked incidents in {time_span_hours or '?'} hours" if len(indices) >= 3 else None
        })

    return sorted(threads, key=lambda t: t["complaint_count"], reverse=True)
