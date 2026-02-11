import atexit
import datetime
import json
import math
import os
import signal
import socket
from contextlib import suppress
from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from zeroconf import IPVersion, ServiceInfo, Zeroconf

app = FastAPI(title="FaceAttend Server")

# CONFIG
DATABASE_FILE = "student_embeddings.json"
ATTENDANCE_LOG = "attendance.csv"
MATCH_THRESHOLD = 1.0
HOST = "0.0.0.0"
PORT = 5000
MDNS_SERVICE_NAME = "FaceAttend Server._faceattend._tcp.local."
MDNS_SERVICE_TYPE = "_faceattend._tcp.local."

zeroconf: Optional[Zeroconf] = None
service_info: Optional[ServiceInfo] = None


class RegistrationCheckRequest(BaseModel):
    reg_no: str = Field(min_length=1)


class RegisterRequest(BaseModel):
    reg_no: str = Field(min_length=1)
    embedding: List[float] = Field(min_length=1)


class AttendanceRequest(BaseModel):
    embedding: List[float] = Field(min_length=1)


# Load existing database
if os.path.exists(DATABASE_FILE):
    with open(DATABASE_FILE, "r", encoding="utf-8") as f:
        student_db: Dict[str, List[float]] = json.load(f)
else:
    student_db = {}


def calculate_distance(emb1: List[float], emb2: List[float]) -> float:
    """Euclidean distance between two vectors."""
    sum_diff = 0.0
    for i in range(len(emb1)):
        diff = emb1[i] - emb2[i]
        sum_diff += diff * diff
    return math.sqrt(sum_diff)


def get_local_ip() -> str:
    """Best-effort local LAN IP discovery for mDNS advertisement."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        hostname_ip = socket.gethostbyname(socket.gethostname())
        return hostname_ip if hostname_ip else "127.0.0.1"


def register_mdns_service() -> None:
    global zeroconf, service_info

    local_ip = get_local_ip()
    zeroconf = Zeroconf(ip_version=IPVersion.V4Only)

    service_info = ServiceInfo(
        type_=MDNS_SERVICE_TYPE,
        name=MDNS_SERVICE_NAME,
        addresses=[socket.inet_aton(local_ip)],
        port=PORT,
        properties={"path": "/"},
        server="faceattend.local.",
    )
    zeroconf.register_service(service_info)
    print(f"📡 mDNS registered: {MDNS_SERVICE_NAME} -> {local_ip}:{PORT}")


def unregister_mdns_service() -> None:
    global zeroconf, service_info

    if zeroconf and service_info:
        with suppress(Exception):
            zeroconf.unregister_service(service_info)
    if zeroconf:
        with suppress(Exception):
            zeroconf.close()




@app.get("/")
def root() -> Dict[str, object]:
    return {"service": "FaceAttend Server", "framework": "fastapi", "port": PORT}

@app.get("/ping")
def ping() -> str:
    return "PONG"


@app.post("/check_registration")
def check_registration(payload: RegistrationCheckRequest) -> Dict[str, bool]:
    return {"exists": payload.reg_no in student_db}


@app.post("/register")
def register_student(payload: RegisterRequest) -> Dict[str, bool]:
    student_db[payload.reg_no] = payload.embedding
    with open(DATABASE_FILE, "w", encoding="utf-8") as f:
        json.dump(student_db, f)

    print(f"✅ Registered Student: {payload.reg_no}")
    return {"success": True}


@app.post("/mark_attendance")
def mark_attendance(payload: AttendanceRequest) -> Dict[str, object]:
    best_match_id = None
    shortest_distance = 10.0

    for reg_no, stored_embedding in student_db.items():
        dist = calculate_distance(payload.embedding, stored_embedding)
        if dist < shortest_distance:
            shortest_distance = dist
            best_match_id = reg_no

    if best_match_id and shortest_distance < MATCH_THRESHOLD:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_LOG, "a", encoding="utf-8") as f:
            f.write(f"{best_match_id},{timestamp},PRESENT\n")

        print(f"✅ Attendance Marked: {best_match_id} (Dist: {shortest_distance:.2f})")
        return {
            "success": True,
            "match_id": best_match_id,
            "distance": shortest_distance,
        }

    print(f"❌ No Match Found. Closest was {best_match_id} (Dist: {shortest_distance:.2f})")
    return {"success": False, "message": "Face not recognized"}


def _signal_handler(signum, frame):  # type: ignore[no-untyped-def]
    unregister_mdns_service()


if __name__ == "__main__":
    register_mdns_service()
    atexit.register(unregister_mdns_service)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    uvicorn.run(app, host=HOST, port=PORT)
