"""
SafeVoice — Secure Anonymous Women Safety Platform — Flask Backend
Fixed version: proper routing, dataset endpoints, training API, model accuracy.
"""
import os, sys, uuid, datetime, json, csv, io
sys.path.insert(0, os.path.dirname(__file__))

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from flask import Flask, request, jsonify, render_template, send_file, Response
try:
    from flask_cors import CORS
    _cors_available = True
except ImportError:
    _cors_available = False

from werkzeug.utils import secure_filename

from security.aes import encrypt, decrypt
from security.hashing import hash_bytes
from models.text_analysis import (analyze_text, find_similar_complaints, update_corpus,
                                    retrain_model, get_model_info)
from models.hotspot import predict_cluster, update_model, get_hotspots
from models.multimodal_fusion import compute_risk_score
from models.timeline_stitcher import stitch_threads
from models.sos_broadcast import send_sos
from database.db import (save_complaint, get_all_complaints, get_complaint_texts,
                          get_complaint_locations, get_dashboard_stats, save_sos)

app = Flask(__name__)
if _cors_available:
    CORS(app)
else:
    @app.after_request
    def add_cors(response):
        response.headers["Access-Control-Allow-Origin"]  = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
        return response

app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
DATASET_DIR   = os.path.join(os.path.dirname(__file__), "dataset")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATASET_DIR,   exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "mp4", "mov", "avi", "pdf"}


def allowed_file(f):
    return "." in f and f.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ── Pages ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/sos")
def sos_page():
    return render_template("sos.html")

@app.route("/dataset")
def dataset_page():
    return render_template("dataset.html")


# ── Complaint submission ──────────────────────────────────────────────────────
@app.route("/api/submit", methods=["POST"])
def submit_complaint():
    try:
        complaint_text = request.form.get("complaint", "").strip()
        if not complaint_text:
            return jsonify({"error": "Complaint text is required"}), 400
        lat = request.form.get("latitude")
        lng = request.form.get("longitude")
        lat = float(lat) if lat else None
        lng = float(lng) if lng else None

        evidence_bytes  = None
        evidence_hash   = None
        filename_stored = None
        if "evidence" in request.files:
            f = request.files["evidence"]
            if f and f.filename and allowed_file(f.filename):
                evidence_bytes = f.read()
                evidence_hash  = hash_bytes(evidence_bytes)
                fname = uuid.uuid4().hex + "_" + secure_filename(f.filename)
                with open(os.path.join(UPLOAD_FOLDER, fname), "wb") as out:
                    out.write(evidence_bytes)
                filename_stored = fname

        result      = compute_risk_score(complaint_text, lat, lng, evidence_hash, evidence_bytes)
        encrypted   = encrypt(complaint_text)
        similar     = find_similar_complaints(complaint_text, get_complaint_texts())

        doc = {
            "complaint_encrypted": encrypted,
            "complaint_preview":   complaint_text[:60] + ("..." if len(complaint_text) > 60 else ""),
            "latitude":            lat,
            "longitude":           lng,
            "risk_score":          result["risk_score"],
            "priority":            result["priority"],
            "severity":            result["text_analysis"]["severity"],
            "suggested_ipc":       result["text_analysis"]["suggested_ipc"],
            "evidence_hash":       evidence_hash,
            "evidence_file":       filename_stored,
            "text_analysis":       result["text_analysis"],
            "location_analysis":   result["location_analysis"],
            "similar_count":       len(similar),
        }
        anon_id = save_complaint(doc)

        locs = get_complaint_locations()
        if len(locs) >= 5:
            update_model(locs)
        update_corpus(get_complaint_texts())

        return jsonify({
            "success":            True,
            "anonymous_id":       anon_id,
            "risk_score":         result["risk_score"],
            "priority":           result["priority"],
            "severity":           result["text_analysis"]["severity"],
            "suggested_ipc":      result["text_analysis"]["suggested_ipc"],
            "keywords_detected":  result["text_analysis"]["matched_keywords"],
            "hotspot":            result["location_analysis"].get("hotspot", False),
            "evidence_hash":      evidence_hash,
            "similar_complaints": len(similar),
            "ml_model_used":            result["text_analysis"].get("ml_used", False),
            "ml_confidence":      result["text_analysis"].get("ml_confidence", 0),
            "message":            "Report submitted anonymously and securely.",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Dashboard endpoints ───────────────────────────────────────────────────────
@app.route("/api/dashboard/stats")
def dashboard_stats():
    return jsonify(get_dashboard_stats())

@app.route("/api/dashboard/complaints")
def dashboard_complaints():
    limit      = int(request.args.get("limit", 50))
    complaints = get_all_complaints(limit)
    safe = []
    for c in complaints:
        safe.append({
            "anonymous_id":  c.get("anonymous_id"),
            "created_at":    c.get("created_at"),
            "priority":      c.get("priority"),
            "severity":      c.get("severity"),
            "risk_score":    c.get("risk_score"),
            "latitude":      c.get("latitude"),
            "longitude":     c.get("longitude"),
            "keywords":      c.get("text_analysis", {}).get("matched_keywords", []),
            "suggested_ipc": c.get("suggested_ipc", []),
            "evidence_hash": c.get("evidence_hash"),
            "similar_count": c.get("similar_count", 0),
            "preview":       c.get("complaint_preview", ""),
        })
    return jsonify(safe)

@app.route("/api/dashboard/hotspots")
def dashboard_hotspots():
    locs = get_complaint_locations()
    if len(locs) >= 5:
        result = update_model(locs)
        return jsonify(result.get("clusters", []))
    return jsonify([])

@app.route("/api/dashboard/threads")
def dashboard_threads():
    complaints = get_all_complaints(200)
    enriched   = [{"anonymous_id": c.get("anonymous_id"), "latitude": c.get("latitude"),
                   "longitude": c.get("longitude"), "timestamp": c.get("created_at"),
                   "text_analysis": c.get("text_analysis", {})} for c in complaints]
    return jsonify(stitch_threads(enriched))


# ── SOS ───────────────────────────────────────────────────────────────────────
@app.route("/api/sos", methods=["POST"])
def trigger_sos():
    data   = request.get_json()
    emails = data.get("trusted_emails", [])
    if not emails:
        return jsonify({"error": "At least one trusted email required"}), 400
    result = send_sos(emails, data.get("latitude"), data.get("longitude"),
                      data.get("message", ""), simulate=data.get("simulate", True))
    save_sos(result)
    # Return a clean copy without MongoDB ObjectId
    clean_result = {
        "sos_id": result.get("sos_id"),
        "timestamp": result.get("timestamp"),
        "contacts_notified": result.get("contacts_notified"),
        "results": result.get("results"),
        "maps_url": result.get("maps_url")
    }
    return jsonify(clean_result)


# ── Health ────────────────────────────────────────────────────────────────────
@app.route("/api/health")
def health():
    stats     = get_dashboard_stats()
    ml_info = get_model_info()
    return jsonify({
        "status":             "ok",
        "mongo":              stats["mongo_connected"],
        "total_complaints":   stats["total"],
        "ml_model_active":    ml_info["ml_model_active"],
        "model_accuracy_pct": ml_info.get("cv_accuracy_pct"),
        "timestamp":          datetime.datetime.utcnow().isoformat(),
    })


# ── ML Training endpoints ─────────────────────────────────────────────────────
@app.route("/api/train", methods=["POST"])
def train_model():
    """Retrain severity classifier from combined dataset CSVs."""
    import csv as csvmod
    texts, labels = [], []
    dataset_files = [
        os.path.join(DATASET_DIR, "training_data.csv"),
        os.path.join(DATASET_DIR, "open_source_supplement.csv"),
    ]
    # Also accept uploaded CSV
    if "csv" in request.files:
        f        = request.files["csv"]
        content  = f.read().decode("utf-8")
        reader   = csvmod.DictReader(io.StringIO(content))
        for row in reader:
            t = row.get("text", "").strip().strip('"')
            l = row.get("label", "").strip()
            if t and l.isdigit():
                texts.append(t)
                labels.append(int(l))

    for path in dataset_files:
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as fh:
                for row in csvmod.DictReader(fh):
                    t = row.get("text", "").strip().strip('"')
                    l = row.get("label", "").strip()
                    if t and l.isdigit():
                        texts.append(t)
                        labels.append(int(l))

    if len(texts) < 20:
        return jsonify({"error": "Insufficient training data", "samples": len(texts)}), 400

    result = retrain_model()
    return jsonify(result)


@app.route("/api/model/info")
def model_info_endpoint():
    return jsonify(get_model_info())


# ── Dataset endpoints ─────────────────────────────────────────────────────────
@app.route("/api/dataset/list")
def dataset_list():
    """List available dataset files with stats."""
    files = []
    for fname in os.listdir(DATASET_DIR):
        if fname.endswith(".csv"):
            path = os.path.join(DATASET_DIR, fname)
            rows = 0
            try:
                with open(path, encoding="utf-8") as fh:
                    rows = sum(1 for _ in csv.reader(fh)) - 1  # subtract header
            except Exception:
                pass
            files.append({
                "name": fname,
                "filename": fname,
                "rows":      rows,
                "size_kb":   round(os.path.getsize(path) / 1024, 1),
                "modified":  datetime.datetime.fromtimestamp(
                                 os.path.getmtime(path)).isoformat(),
            })
    return jsonify(files)


@app.route("/api/dataset/download/<filename>")
def dataset_download(filename):
    """Download a specific dataset CSV file."""
    safe_name = secure_filename(filename)
    path      = os.path.join(DATASET_DIR, safe_name)
    if not os.path.exists(path) or not safe_name.endswith(".csv"):
        return jsonify({"error": "File not found"}), 404
    return send_file(path, mimetype="text/csv",
                     as_attachment=True, download_name=safe_name)


@app.route("/api/dataset/preview/<filename>")
def dataset_preview(filename):
    """Return first 50 rows of a dataset as JSON."""
    safe_name = secure_filename(filename)
    path      = os.path.join(DATASET_DIR, safe_name)
    if not os.path.exists(path) or not safe_name.endswith(".csv"):
        return jsonify({"error": "File not found"}), 404
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            if i >= 50:
                break
            rows.append(dict(row))
    return jsonify(rows)


@app.route("/api/dataset/download-all")
def dataset_download_all():
    """Download combined dataset (all CSVs merged) as single CSV."""
    import io as _io
    output   = _io.StringIO()
    writer   = csv.writer(output)
    writer.writerow(["text", "severity", "label"])
    for fname in sorted(os.listdir(DATASET_DIR)):
        if fname.endswith(".csv"):
            path = os.path.join(DATASET_DIR, fname)
            with open(path, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    t = row.get("text", "").strip().strip('"')
                    s = row.get("severity", "").strip()
                    l = row.get("label", "").strip()
                    if t:
                        writer.writerow([t, s, l])
    output.seek(0)
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":
                             "attachment; filename=safevoice_dataset_combined.csv"})




@app.route("/api/dataset/preview")
def dataset_preview_default():
    """Return ALL rows of training_data.csv as JSON (for frontend browser)."""
    path = os.path.join(DATASET_DIR, "training_data.csv")
    if not os.path.exists(path):
        return jsonify({"error": "Dataset not found", "total": 0, "rows": []}), 404
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(dict(row))
    return jsonify({"total": len(rows), "rows": rows})


@app.route("/api/dataset/stats")
def dataset_stats():
    """Dataset label distribution stats."""
    path = os.path.join(DATASET_DIR, "training_data.csv")
    if not os.path.exists(path):
        return jsonify({"total": 0, "by_severity": {}})
    by_sev = {}
    rows   = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows += 1
            s = row.get("severity", "unknown")
            by_sev[s] = by_sev.get(s, 0) + 1
    return jsonify({"total": rows, "by_severity": by_sev})


@app.route("/api/dataset/upload", methods=["POST"])
def dataset_upload():
    """Upload additional training rows (CSV) to append to training_data.csv."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "Only CSV files accepted"}), 400
    content_bytes = f.read().decode("utf-8")
    reader   = csv.DictReader(io.StringIO(content_bytes))
    required = {"text", "severity", "label"}
    if not required.issubset(set(reader.fieldnames or [])):
        return jsonify({"error": f"CSV must have columns: {required}"}), 400
    new_rows = list(reader)
    if not new_rows:
        return jsonify({"error": "No rows in uploaded CSV"}), 400
    main_path = os.path.join(DATASET_DIR, "training_data.csv")
    exists    = os.path.exists(main_path)
    with open(main_path, "a", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=["text","severity","label"])
        if not exists:
            writer.writeheader()
        writer.writerows(new_rows)
    return jsonify({
        "success":    True,
        "rows_added": len(new_rows),
        "message":    f"Added {len(new_rows)} rows. Use /api/train to retrain the model.",
    })


@app.route("/api/dashboard/export")
def dashboard_export():
    """Export all complaints as anonymised JSON (no encrypted text)."""
    complaints = get_all_complaints(1000)
    export = [{
        "anonymous_id":  c.get("anonymous_id"),
        "created_at":    c.get("created_at"),
        "priority":      c.get("priority"),
        "severity":      c.get("severity"),
        "risk_score":    c.get("risk_score"),
        "latitude":      c.get("latitude"),
        "longitude":     c.get("longitude"),
        "keywords":      c.get("text_analysis", {}).get("matched_keywords", []),
        "suggested_ipc": c.get("suggested_ipc", []),
        "similar_count": c.get("similar_count", 0),
    } for c in complaints]
    import io as _io
    buf = _io.BytesIO(json.dumps(export, indent=2).encode())
    buf.seek(0)
    return send_file(buf, mimetype="application/json",
                     as_attachment=True,
                     download_name="safevoice_complaints_export.json")

# ── Seed / demo ───────────────────────────────────────────────────────────────
@app.route("/api/seed", methods=["POST"])
def seed_demo():
    import random
    demo = [
        ("A man was following me from the metro station to my apartment. He kept getting closer.", 13.0827, 80.2707),
        ("Group of men eve teasing and making inappropriate comments near the bus stop.", 13.0569, 80.2425),
        ("Someone tried to grab my bag and threatened me with a knife near the market.", 13.0878, 80.2785),
        ("A person has been stalking me for the past week. Saw him again outside my office.", 13.0674, 80.2376),
        ("Verbal harassment and intimidation by auto driver who refused to let me out.", 13.0550, 80.2707),
        ("Man exposed himself near the park. Very disturbing. Children were nearby.", 13.0900, 80.2600),
        ("Suspicious person loitering outside my building at night for multiple days.", 13.0750, 80.2650),
        ("Received repeated threatening calls. The person said he knows where I live.", 13.0600, 80.2500),
        ("Assault near the bus terminus. Someone tried to forcibly pull me into a vehicle.", 13.0820, 80.2690),
        ("Harassment at workplace by male colleague who keeps touching without consent.", 13.0700, 80.2800),
        ("A drunk man attacked me near the shopping mall. Bystanders helped.", 13.0850, 80.2720),
        ("Someone tried to kidnap me from the parking lot. I managed to escape and called for help.", 13.0620, 80.2450),
    ]
    added = 0
    for text, blat, blng in demo:
        jlat   = blat + random.uniform(-0.005, 0.005)
        jlng   = blng + random.uniform(-0.005, 0.005)
        result = compute_risk_score(text, jlat, jlng)
        doc    = {
            "complaint_encrypted": encrypt(text),
            "complaint_preview":   text[:60] + "...",
            "latitude":            jlat, "longitude": jlng,
            "risk_score":          result["risk_score"],
            "priority":            result["priority"],
            "severity":            result["text_analysis"]["severity"],
            "suggested_ipc":       result["text_analysis"]["suggested_ipc"],
            "text_analysis":       result["text_analysis"],
            "location_analysis":   result["location_analysis"],
            "evidence_hash":       None, "similar_count": 0,
        }
        save_complaint(doc)
        added += 1
    locs = get_complaint_locations()
    if len(locs) >= 5:
        update_model(locs)
    update_corpus(get_complaint_texts())
    return jsonify({"seeded": added, "message": f"Added {added} demo complaints"})


if __name__ == "__main__":
    print("SafeVoice Women Safety Platform starting...")
    print("  User portal:   http://localhost:5000")
    print("  Dashboard:     http://localhost:5000/dashboard")
    print("  SOS:           http://localhost:5000/sos")
    print("  Dataset:       http://localhost:5000/dataset")
    app.run(debug=True, host="0.0.0.0", port=5000)
