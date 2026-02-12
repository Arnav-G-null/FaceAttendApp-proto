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

from fastapi import FastAPI
from pydantic import BaseModel, Field
from zeroconf import ServiceInfo, Zeroconf

# CONFIG
DATABASE_FILE = "student_embeddings.json"
ATTENDANCE_LOG = "attendance.csv"
SERVICE_TYPE = "_faceattend._tcp.local."
SERVICE_NAME = "FaceAttend Server"
SERVER_PORT = int(os.getenv("PORT", "5000"))
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "1.0"))

app = FastAPI(title="FaceAttend Server", version="1.1.0")


class RegistrationCheckRequest(BaseModel):
    reg_no: str = Field(min_length=1)


class RegisterRequest(BaseModel):
    reg_no: str = Field(min_length=1)
    embedding: List[float]


class AttendanceRequest(BaseModel):
    embedding: List[float]


class EmbeddingStore:
    """Load and persist student embeddings in local JSON storage."""

    def __init__(self, db_file: str) -> None:
        self.db_file = db_file
        self.student_db: Dict[str, List[float]] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.db_file):
            self.student_db = {}
            return

        with open(self.db_file, "r", encoding="utf-8") as file:
            self.student_db = json.load(file)

    def save(self) -> None:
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


@app.on_event("startup")
def startup_event() -> None:
    global mdns_thread
    mdns_thread = threading.Thread(target=register_mdns_safe, daemon=True)
    mdns_thread.start()


@app.on_event("shutdown")
def shutdown_event() -> None:
    unregister_mdns()


atexit.register(unregister_mdns)


@app.get("/ping")
def ping() -> dict[str, str]:
    return {"status": "PONG"}


@app.post("/check_registration")
def check_registration(data: RegistrationCheckRequest) -> dict[str, bool]:
    return {"exists": data.reg_no in store.student_db}


@app.post("/register")
def register_student(data: RegisterRequest) -> dict[str, object]:
    """Save a student embedding locally in JSON storage."""
    if not data.embedding:
        return {"success": False, "message": "Embedding is required"}

def register_student(data: RegisterRequest) -> dict[str, bool]:
    """Save a student embedding locally in JSON storage."""
    store.student_db[data.reg_no] = data.embedding
    store.save()
    print(f"✅ Registered Student: {data.reg_no}")
    return {"success": True}


@app.post("/mark_attendance")
def mark_attendance(data: AttendanceRequest) -> dict[str, object]:
    """Find nearest stored embedding and mark attendance if within threshold."""
    if not store.student_db:
        return {"success": False, "message": "No registered students"}

    if not data.embedding:
        return {"success": False, "message": "No embedding provided"}

    best_match_id: str | None = None
    shortest_distance = float("inf")

    for reg_no, stored_embedding in store.student_db.items():
        if len(stored_embedding) != len(data.embedding):
            continue

        dist = calculate_distance(data.embedding, stored_embedding)
        if dist < shortest_distance:
            shortest_distance = dist
            best_match_id = reg_no

    if best_match_id is None:
        return {"success": False, "message": "No compatible embeddings found"}

    if shortest_distance < MATCH_THRESHOLD and best_match_id:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_LOG, "a", encoding="utf-8") as file:
            file.write(f"{best_match_id},{timestamp},PRESENT\n")

        print(f"✅ Attendance Marked: {best_match_id} (Dist: {shortest_distance:.2f})")
        return {
            "success": True,
            "match_id": best_match_id,
            "distance": shortest_distance,
        }

    print(f"❌ No Match Found. Closest was {best_match_id} (Dist: {shortest_distance:.2f})")
    return {"success": False, "message": "Face not recognized"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=SERVER_PORT, reload=False)
