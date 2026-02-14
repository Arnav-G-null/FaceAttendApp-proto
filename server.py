from __future__ import annotations

import atexit
import datetime
import json
import math
import os
import socket
import threading
from contextlib import suppress
from typing import Dict, List
from wsgiref.simple_server import make_server

from flask import Flask, jsonify, request
from zeroconf import ServiceInfo, Zeroconf

# CONFIG
DATABASE_FILE = "student_embeddings.json"
ATTENDANCE_LOG = "attendance.csv"
SERVICE_TYPE = "_faceattend._tcp.local."
SERVICE_NAME = "FaceAttend Server"
SERVER_PORT = int(os.getenv("PORT", "5000"))
# CRITICAL FIX: Lowered threshold from 1.0 to 0.6 for FaceNet Euclidean distance
# FaceNet distances: Same person = 0.4-0.8, Different person = 1.0+
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.6"))

app = Flask(__name__)


class EmbeddingStore:
    """Load and persist student embeddings in local JSON storage."""

    def __init__(self, db_file: str) -> None:
        self.db_file = db_file
        self.student_db: Dict[str, List[float]] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.db_file):
            self.student_db = {}
            return

        try:
            with open(self.db_file, "r", encoding="utf-8") as file:
                raw = json.load(file)
            self.student_db = {
                str(reg): [float(v) for v in embedding]
                for reg, embedding in raw.items()
                if isinstance(embedding, list) and embedding
            }
        except Exception as exc:
            print(f"Failed loading {self.db_file}: {exc}")
            self.student_db = {}

    def save(self) -> None:
        with self._lock:
            with open(self.db_file, "w", encoding="utf-8") as file:
                json.dump(self.student_db, file)


store = EmbeddingStore(DATABASE_FILE)
zeroconf: Zeroconf | None = None
service_info: ServiceInfo | None = None
mdns_thread: threading.Thread | None = None


def calculate_distance(emb1: List[float], emb2: List[float]) -> float:
    """Euclidean distance between two vectors with equal dimensionality."""
    sum_diff = 0.0
    for i in range(len(emb1)):
        diff = emb1[i] - emb2[i]
        sum_diff += diff * diff
    return math.sqrt(sum_diff)


def normalize_embedding(embedding: List[float]) -> List[float]:
    """L2 normalization for better distance consistency."""
    magnitude = math.sqrt(sum(x * x for x in embedding))
    if magnitude < 1e-10:
        return embedding
    return [x / magnitude for x in embedding]


def validate_embedding(embedding: List[float]) -> bool:
    """Validate embedding quality (check for zeros or extreme values)."""
    if not embedding or len(embedding) < 128:
        return False
    
    # Check if too many zeros (indicates poor quality)
    zero_count = sum(1 for x in embedding if abs(x) < 1e-6)
    if zero_count > len(embedding) * 0.5:  # More than 50% zeros
        return False
    
    # Check for extreme values
    if any(abs(x) > 100 for x in embedding):
        return False
    
    return True


def parse_embedding(value: object) -> List[float] | None:
    if not isinstance(value, list) or not value:
        return None

    try:
        parsed = [float(v) for v in value]
    except (TypeError, ValueError):
        return None

    for v in parsed:
        if not math.isfinite(v):
            return None

    return parsed


def get_local_ipv4() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def register_mdns() -> None:
    global zeroconf, service_info

    ip = get_local_ipv4()
    instance_name = f"{SERVICE_NAME}.{SERVICE_TYPE}"

    zeroconf = Zeroconf()
    service_info = ServiceInfo(
        type_=SERVICE_TYPE,
        name=instance_name,
        addresses=[socket.inet_aton(ip)],
        port=SERVER_PORT,
        properties={"path": "/"},
        server=f"{socket.gethostname()}.local.",
    )
    zeroconf.register_service(service_info)
    print(f"mDNS service announced at {ip}:{SERVER_PORT} as '{instance_name}'")


def register_mdns_safe() -> None:
    try:
        register_mdns()
    except Exception as exc:
        print(f"mDNS registration skipped: {exc}")


def unregister_mdns() -> None:
    global zeroconf, service_info
    if zeroconf and service_info:
        with suppress(Exception):
            zeroconf.unregister_service(service_info)
        with suppress(Exception):
            zeroconf.close()
    zeroconf = None
    service_info = None


def start_mdns_background() -> None:
    global mdns_thread
    if mdns_thread and mdns_thread.is_alive():
        return
    mdns_thread = threading.Thread(target=register_mdns_safe, daemon=True)
    mdns_thread.start()


atexit.register(unregister_mdns)


@app.get("/ping")
def ping():
    return jsonify({"status": "PONG"})


@app.get("/")
def root():
    return jsonify({"status": "FaceAttend server running"})


@app.post("/check_registration")
def check_registration():
    data = request.get_json(silent=True) or {}
    reg_no = str(data.get("reg_no", "")).strip()
    if not reg_no:
        return jsonify({"exists": False, "message": "reg_no is required"}), 400
    return jsonify({"exists": reg_no in store.student_db})


@app.post("/register")
def register_student():
    data = request.get_json(silent=True) or {}
    reg_no = str(data.get("reg_no", "")).strip()
    embedding = parse_embedding(data.get("embedding"))

    if not reg_no:
        return jsonify({"success": False, "message": "reg_no is required"}), 400
    if embedding is None:
        return jsonify({"success": False, "message": "Valid embedding is required"}), 400
    
    # Validate embedding quality
    if not validate_embedding(embedding):
        return jsonify({"success": False, "message": "Poor quality embedding. Please capture face again with better lighting and frontal angle."}), 400

    # Normalize embedding for consistent distance calculation
    normalized_embedding = normalize_embedding(embedding)

    try:
        store.student_db[reg_no] = normalized_embedding
        store.save()
    except Exception as exc:
        print(f"Registration failed for {reg_no}: {exc}")
        return jsonify({"success": False, "message": "Failed to save embedding"}), 500

    print(f"Registered student: {reg_no} (dim={len(normalized_embedding)})")
    return jsonify({"success": True, "dimension": len(normalized_embedding)})


@app.post("/mark_attendance")
def mark_attendance():
    data = request.get_json(silent=True) or {}
    reg_no = str(data.get("reg_no", "")).strip()
    live_embedding = parse_embedding(data.get("embedding"))

    if not reg_no:
        return jsonify({"success": False, "message": "reg_no is required"}), 400
    if live_embedding is None:
        return jsonify({"success": False, "message": "No valid embedding provided"}), 400

    # Validate embedding quality
    if not validate_embedding(live_embedding):
        return jsonify({"success": False, "message": "Poor quality face capture. Try again with better lighting."}), 400

    if reg_no not in store.student_db:
        return jsonify({"success": False, "message": "Registration number not found. Please register first."}), 404

    stored_embedding = store.student_db[reg_no]
    if len(stored_embedding) != len(live_embedding):
        return jsonify({"success": False, "message": "Embedding dimension mismatch"}), 400

    # Normalize live embedding
    normalized_live = normalize_embedding(live_embedding)
    
    distance = calculate_distance(normalized_live, stored_embedding)

    print(f"Verification attempt for {reg_no}: distance={distance:.4f}, threshold={MATCH_THRESHOLD}")

    if distance < MATCH_THRESHOLD:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_LOG, "a", encoding="utf-8") as file:
            file.write(f"{reg_no},{timestamp},PRESENT,{distance:.4f}\n")

        print(f"✅ Attendance marked: {reg_no} (distance={distance:.4f})")
        return jsonify(
            {
                "success": True,
                "match_id": reg_no,
                "distance": distance,
            }
        )

    print(f"❌ Face mismatch for {reg_no} (distance={distance:.4f} >= threshold {MATCH_THRESHOLD})")
    return jsonify({
        "success": False, 
        "message": f"Face does not match registration. Distance: {distance:.2f}",
        "distance": distance
    }), 401


if __name__ == "__main__":
    start_mdns_background()
    print(f"Starting Flask WSGI server on 0.0.0.0:{SERVER_PORT}")
    print(f"Match Threshold: {MATCH_THRESHOLD}")
    app.run(host="0.0.0.0", port=SERVER_PORT, debug=False, threaded=True)
