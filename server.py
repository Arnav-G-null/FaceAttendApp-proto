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
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "1.0"))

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

    try:
        store.student_db[reg_no] = embedding
        store.save()
    except Exception as exc:
        print(f"Registration failed for {reg_no}: {exc}")
        return jsonify({"success": False, "message": "Failed to save embedding"}), 500

    print(f"Registered student: {reg_no} (dim={len(embedding)})")
    return jsonify({"success": True, "dimension": len(embedding)})


@app.post("/mark_attendance")
def mark_attendance():
    data = request.get_json(silent=True) or {}
    live_embedding = parse_embedding(data.get("embedding"))

    if live_embedding is None:
        return jsonify({"success": False, "message": "No valid embedding provided"}), 400

    if not store.student_db:
        return jsonify({"success": False, "message": "No registered students"}), 404

    best_match_id: str | None = None
    shortest_distance = float("inf")

    for reg_no, stored_embedding in store.student_db.items():
        if len(stored_embedding) != len(live_embedding):
            continue

        dist = calculate_distance(live_embedding, stored_embedding)
        if dist < shortest_distance:
            shortest_distance = dist
            best_match_id = reg_no

    if best_match_id is None:
        return jsonify({"success": False, "message": "No compatible embeddings found"}), 400

    if shortest_distance < MATCH_THRESHOLD:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_LOG, "a", encoding="utf-8") as file:
            file.write(f"{best_match_id},{timestamp},PRESENT\n")

        print(f"Attendance marked: {best_match_id} (distance={shortest_distance:.4f})")
        return jsonify(
            {
                "success": True,
                "match_id": best_match_id,
                "distance": shortest_distance,
            }
        )

    print(f"No match found. Closest={best_match_id} distance={shortest_distance:.4f}")
    return jsonify({"success": False, "message": "Face not recognized"}), 401


if __name__ == "__main__":
    start_mdns_background()
    print(f"Starting Flask WSGI server on 0.0.0.0:{SERVER_PORT}")
    app.run(host="0.0.0.0", port=SERVER_PORT, debug=False, threaded=True)
