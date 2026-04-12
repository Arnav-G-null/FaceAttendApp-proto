from __future__ import annotations

import atexit
import datetime as dt
import json
import math
import os
import socket
import threading
from contextlib import suppress
from typing import Dict, List, Optional

from flask import Flask, jsonify, request

try:
    from zeroconf import ServiceInfo, Zeroconf
except Exception:
    ServiceInfo = None
    Zeroconf = None

DATABASE_FILE = "student_embeddings.json"
ATTENDANCE_LOG = "attendance.csv"
SERVICE_TYPE = "_faceattend._tcp.local."
SERVICE_NAME = "FaceAttend-Server"
SERVER_PORT = int(os.getenv("PORT", "5000"))
COSINE_THRESHOLD = float(os.getenv("COSINE_THRESHOLD", "0.58"))
MAX_SAMPLES_PER_USER = int(os.getenv("MAX_SAMPLES_PER_USER", "20"))

app = Flask(__name__)


def parse_embedding(value: object) -> Optional[List[float]]:
    if not isinstance(value, list) or not value:
        return None
    try:
        arr = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(x) for x in arr):
        return None
    return arr


def parse_embeddings(value: object) -> List[List[float]]:
    if not isinstance(value, list):
        return []

    # Could be one embedding [...], or list of embeddings [[...], [...]]
    if value and isinstance(value[0], (int, float)):
        single = parse_embedding(value)
        return [single] if single else []

    parsed: List[List[float]] = []
    for item in value:
        emb = parse_embedding(item)
        if emb:
            parsed.append(emb)
    return parsed


class EmbeddingStore:
    """reg_no -> list of embeddings"""

    def __init__(self, db_file: str) -> None:
        self.db_file = db_file
        self.student_db: Dict[str, List[List[float]]] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.db_file):
            self.student_db = {}
            return

        try:
            with open(self.db_file, "r", encoding="utf-8") as f:
                raw = json.load(f)

            cleaned: Dict[str, List[List[float]]] = {}
            for reg_no, value in raw.items():
                samples = parse_embeddings(value)
                if samples:
                    cleaned[str(reg_no)] = samples
                    continue

                # backward compatibility: old format reg_no -> [float,...]
                one = parse_embedding(value)
                if one:
                    cleaned[str(reg_no)] = [one]

            self.student_db = cleaned
            print(f"Loaded {len(self.student_db)} users from {self.db_file}")
        except Exception as exc:
            print(f"Failed loading DB: {exc}")
            self.student_db = {}

    def _persist(self) -> None:
        with open(self.db_file, "w", encoding="utf-8") as f:
            json.dump(self.student_db, f)

    def add_embeddings(self, reg_no: str, embeddings: List[List[float]]) -> int:
        with self._lock:
            existing = self.student_db.get(reg_no, [])
            if not existing:
                self.student_db[reg_no] = embeddings[:MAX_SAMPLES_PER_USER]
            else:
                dim = len(existing[0])
                filtered = [e for e in embeddings if len(e) == dim]
                existing.extend(filtered)
                # keep most recent samples (bounded)
                self.student_db[reg_no] = existing[-MAX_SAMPLES_PER_USER:]

            self._persist()
            return len(self.student_db[reg_no])


store = EmbeddingStore(DATABASE_FILE)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    den = na * nb
    return 0.0 if den == 0 else dot / den


def get_local_ipv4() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        sock.close()


def append_attendance_line(reg_no: str, similarity: float, source: str) -> None:
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(ATTENDANCE_LOG, "a", encoding="utf-8") as f:
        f.write(f"{reg_no},{ts},{similarity:.6f},{source}\n")


zeroconf: Optional[Zeroconf] = None
service_info = None


def start_mdns() -> None:
    global zeroconf, service_info
    if Zeroconf is None or ServiceInfo is None:
        print("zeroconf not installed; skipping mDNS")
        return

    ip = get_local_ipv4()
    name = f"{SERVICE_NAME}.{SERVICE_TYPE}"
    try:
        zeroconf = Zeroconf()
        service_info = ServiceInfo(
            type_=SERVICE_TYPE,
            name=name,
            addresses=[socket.inet_aton(ip)],
            port=SERVER_PORT,
            properties={"path": "/"},
            server=f"{socket.gethostname()}.local.",
        )
        zeroconf.register_service(service_info)
        print(f"mDNS registered: {name} -> {ip}:{SERVER_PORT}")
    except Exception as exc:
        print(f"mDNS registration failed: {exc}")


def stop_mdns() -> None:
    global zeroconf, service_info
    if zeroconf and service_info:
        with suppress(Exception):
            zeroconf.unregister_service(service_info)
        with suppress(Exception):
            zeroconf.close()
    zeroconf = None
    service_info = None


atexit.register(stop_mdns)


@app.get("/")
def root():
    return jsonify({"status": "FaceAttend server running"}), 200


@app.get("/ping")
def ping():
    return jsonify({"status": "PONG"}), 200


@app.post("/check_registration")
def check_registration():
    data = request.get_json(silent=True) or {}
    reg_no = str(data.get("reg_no", "")).strip()
    if not reg_no:
        return jsonify({"exists": False, "message": "reg_no is required"}), 400
    return jsonify({"exists": reg_no in store.student_db}), 200


@app.post("/register")
def register():
    data = request.get_json(silent=True) or {}
    reg_no = str(data.get("reg_no", "")).strip()

    if not reg_no:
        return jsonify({"success": False, "message": "reg_no is required"}), 400

    incoming = parse_embeddings(data.get("embeddings"))
    if not incoming:
        one = parse_embedding(data.get("embedding"))
        if one:
            incoming = [one]

    if not incoming:
        return jsonify({"success": False, "message": "Valid embedding(s) required"}), 400

    existing = store.student_db.get(reg_no)
    if existing and len(existing[0]) != len(incoming[0]):
        return jsonify({"success": False, "message": "Embedding dimension mismatch"}), 400

    total = store.add_embeddings(reg_no, incoming)

    return jsonify({
        "success": True,
        "message": "Registration samples saved",
        "reg_no": reg_no,
        "saved_now": len(incoming),
        "total_samples": total,
        "dimension": len(incoming[0]),
    }), 200


@app.get("/embeddings/<reg_no>")
def get_embeddings(reg_no: str):
    reg_no = reg_no.strip()
    if not reg_no:
        return jsonify({"success": False, "message": "reg_no is required"}), 400

    samples = store.student_db.get(reg_no)
    if not samples:
        return jsonify({"success": False, "message": "User not found"}), 404

    # return both for backward compatibility
    return jsonify({
        "success": True,
        "registrationNumber": reg_no,
        "name": reg_no,
        "embedding": samples[0],
        "embeddings": samples,
        "count": len(samples),
    }), 200


@app.post("/attendance/mark")
def attendance_mark():
    data = request.get_json(silent=True) or {}
    reg_no = str(data.get("registrationNumber", "")).strip()
    similarity = data.get("similarity")

    if not reg_no:
        return jsonify({"success": False, "message": "registrationNumber is required"}), 400
    if similarity is None:
        return jsonify({"success": False, "message": "similarity is required"}), 400
    if reg_no not in store.student_db:
        return jsonify({"success": False, "message": "Registration number not found"}), 404

    try:
        similarity_f = float(similarity)
    except (TypeError, ValueError):
        return jsonify({"success": False, "message": "similarity must be numeric"}), 400

    append_attendance_line(reg_no, similarity_f, "attendance/mark")
    return jsonify({
        "success": True,
        "message": "Attendance marked successfully",
        "attendanceId": f"{reg_no}-{int(dt.datetime.now().timestamp())}",
    }), 200


@app.post("/mark_attendance")
def mark_attendance_legacy():
    data = request.get_json(silent=True) or {}
    reg_no = str(data.get("reg_no", "")).strip()
    live_embedding = parse_embedding(data.get("embedding"))

    if not reg_no:
        return jsonify({"success": False, "message": "reg_no is required"}), 400
    if live_embedding is None:
        return jsonify({"success": False, "message": "No valid embedding provided"}), 400

    samples = store.student_db.get(reg_no)
    if not samples:
        return jsonify({"success": False, "message": "Registration number not found"}), 404

    similarities = [
        cosine_similarity(live_embedding, s)
        for s in samples
        if len(s) == len(live_embedding)
    ]
    if not similarities:
        return jsonify({"success": False, "message": "Embedding dimension mismatch"}), 400

    best_similarity = max(similarities)

    if best_similarity < COSINE_THRESHOLD:
        return jsonify({
            "success": False,
            "message": f"Face not recognized. Similarity: {best_similarity:.2f}, Required: {COSINE_THRESHOLD:.2f}",
        }), 401

    append_attendance_line(reg_no, best_similarity, "mark_attendance")
    return jsonify({
        "success": True,
        "message": "Attendance marked successfully",
        "match_id": reg_no,
        "distance": best_similarity,
    }), 200


@app.get("/stats")
def stats():
    return jsonify({
        "total_users": len(store.student_db),
        "total_samples": sum(len(v) for v in store.student_db.values()),
        "server_time": dt.datetime.now().isoformat(),
        "cosine_threshold": COSINE_THRESHOLD,
    }), 200


if __name__ == "__main__":
    print("=" * 60)
    print("Face Attendance Server Starting...")
    print(f"Port: {SERVER_PORT}")
    print(f"DB: {DATABASE_FILE}")
    print(f"Cosine threshold: {COSINE_THRESHOLD}")
    print("=" * 60)

    start_mdns()
    app.run(host="0.0.0.0", port=SERVER_PORT, debug=False, threaded=True)
