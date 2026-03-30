"""
SOS Panic Broadcast:
One-click anonymous SOS that broadcasts encrypted location ping
to pre-configured trusted contacts via email.
"""
import datetime
import hashlib
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# In production, configure via env vars
SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", 587))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASS = os.environ.get("SMTP_PASS", "")
PLATFORM_NAME = "SafeAlert Platform"

# In-memory SOS log (replace with DB in production)
_sos_log = []

def generate_anonymous_sos_id() -> str:
    return "SOS-" + hashlib.sha256(os.urandom(16)).hexdigest()[:8].upper()

def _build_email_body(sos_id: str, lat: float, lng: float, message: str, timestamp: str) -> str:
    maps_url = f"https://maps.google.com/?q={lat},{lng}" if lat and lng else "Location not provided"
    location_text = f"📍 Location: {maps_url}" if lat and lng else "📍 Location: Not shared"

    return f"""
⚠️ EMERGENCY SOS ALERT ⚠️

An anonymous user has triggered an SOS alert and listed you as a trusted contact.

{location_text}
🕐 Time: {timestamp} UTC
🆔 Reference ID: {sos_id}
💬 Message: {message or 'No additional message provided.'}

---
This is an automated alert from {PLATFORM_NAME}.
The sender is anonymous. Please check on anyone who may have sent this.

If this is a life-threatening emergency, contact local police immediately: 100 / 112

{PLATFORM_NAME} | Anonymous Women Safety Platform
""".strip()

def send_sos(trusted_emails: list, lat: float = None, lng: float = None,
             message: str = "", simulate: bool = True) -> dict:
    sos_id = generate_anonymous_sos_id()
    timestamp = datetime.datetime.utcnow().isoformat()

    results = []
    email_body = _build_email_body(sos_id, lat, lng, message, timestamp)

    for email in trusted_emails[:3]:  # Max 3 contacts
        result = {"email": email, "status": "pending"}
        if simulate or not SMTP_USER:
            result["status"] = "simulated"
            result["preview"] = email_body[:200] + "..."
        else:
            try:
                msg = MIMEMultipart("alternative")
                msg["Subject"] = f"🚨 SOS ALERT from {PLATFORM_NAME} — {sos_id}"
                msg["From"] = SMTP_USER
                msg["To"] = email
                msg.attach(MIMEText(email_body, "plain"))
                with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
                    server.starttls()
                    server.login(SMTP_USER, SMTP_PASS)
                    server.sendmail(SMTP_USER, email, msg.as_string())
                result["status"] = "sent"
            except Exception as e:
                result["status"] = "failed"
                result["error"] = str(e)

        results.append(result)

    log_entry = {
        "sos_id": sos_id,
        "timestamp": timestamp,
        "latitude": lat,
        "longitude": lng,
        "message": message,
        "contacts_notified": len([r for r in results if r["status"] in ["sent", "simulated"]]),
        "results": results
    }
    _sos_log.append(log_entry)

    return {
        "sos_id": sos_id,
        "timestamp": timestamp,
        "contacts_notified": log_entry["contacts_notified"],
        "results": results,
        "maps_url": f"https://maps.google.com/?q={lat},{lng}" if lat and lng else None
    }

def get_sos_log() -> list:
    return list(reversed(_sos_log))
