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

from flask import Flask, jsonify, request
from zeroconf import ServiceInfo, Zeroconf
import socket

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
        # Create a socket to determine local IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        return local_ip
    except Exception:
        return "127.0.0.1"

# ============= API ENDPOINTS =============

    ip = get_local_ipv4()
    instance_name = f"{SERVICE_NAME}.{SERVICE_TYPE}"

@app.route('/check_registration', methods=['POST'])
def check_registration():
    """Check if registration number exists"""
    try:
        data = request.json
        reg_no = data.get('reg_no')
        
        if not reg_no:
            return jsonify({"success": False, "message": "Registration number required"}), 400
        
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        
        c.execute('SELECT reg_number FROM users WHERE reg_number = ?', (reg_no,))
        result = c.fetchone()
        
        conn.close()
        
        exists = result is not None
        return jsonify({"exists": exists}), 200
        
    except Exception as e:
        logger.error(f"Error checking registration: {str(e)}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/register', methods=['POST'])
def register():
    """Register a new user with 512D face embedding"""
    try:
        data = request.json
        reg_number = data.get('reg_no')
        embedding = data.get('embedding')
        
        if not reg_number or not embedding:
            return jsonify({
                "success": False, 
                "message": "Registration number and embedding required"
            }), 400
        
        # Validate embedding dimension (should be 512)
        if len(embedding) != 512:
            return jsonify({
                "success": False,
                "message": f"Invalid embedding dimension. Expected 512, got {len(embedding)}"
            }), 400
        
        # Convert to numpy array and store as binary
        embedding_array = np.array(embedding, dtype=np.float32)
        embedding_bytes = embedding_array.tobytes()
        
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        
        # Check if already exists
        c.execute('SELECT reg_number FROM users WHERE reg_number = ?', (reg_number,))
        if c.fetchone():
            conn.close()
            return jsonify({
                "success": False,
                "message": "Registration number already exists"
            }), 400
        
        # Insert new user
        c.execute(
            'INSERT INTO users (reg_number, name, embedding) VALUES (?, ?, ?)',
            (reg_number, reg_number, embedding_bytes)  # Using reg_number as name for now
        )
        
        conn.commit()
        conn.close()
        
        logger.info(f"User registered: {reg_number}")
        return jsonify({
            "success": True,
            "message": "Registration successful",
            "userId": reg_number
        }), 200
        
    except Exception as e:
        logger.error(f"Registration error: {str(e)}")
        return jsonify({
            "success": False,
            "message": f"Registration failed: {str(e)}"
        }), 500

@app.route('/embeddings/<reg_number>', methods=['GET'])
def get_embeddings(reg_number):
    """Get face embeddings for a registered user"""
    try:
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        
        c.execute('SELECT name, embedding FROM users WHERE reg_number = ?', (reg_number,))
        result = c.fetchone()
        
        conn.close()
        
        if result:
            name, embedding_bytes = result
            # Convert binary back to list
            embedding_array = np.frombuffer(embedding_bytes, dtype=np.float32)
            embedding_list = embedding_array.tolist()
            
            logger.info(f"Embeddings retrieved for: {reg_number} (dim: {len(embedding_list)})")
            
            return jsonify({
                'success': True,
                'registrationNumber': reg_number,
                'name': name,
                'embedding': embedding_list
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': 'User not found'
            }), 404
            
    except Exception as e:
        logger.error(f"Error getting embeddings: {str(e)}")
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    """
    Mark attendance by comparing face embeddings
    Uses cosine similarity for comparison
    """
    try:
        data = request.json
        reg_number = data.get('reg_no')
        captured_embedding = data.get('embedding')
        
        if not reg_number or not captured_embedding:
            return jsonify({
                "success": False,
                "message": "Registration number and embedding required"
            }), 400
        
        # Validate embedding dimension
        if len(captured_embedding) != 512:
            return jsonify({
                "success": False,
                "message": f"Invalid embedding dimension. Expected 512, got {len(captured_embedding)}"
            }), 400
        
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        
        # Get stored embedding
        c.execute('SELECT name, embedding FROM users WHERE reg_number = ?', (reg_number,))
        result = c.fetchone()
        
        if not result:
            conn.close()
            return jsonify({
                "success": False,
                "message": "Registration number not found"
            }), 404
        
        name, stored_embedding_bytes = result
        stored_embedding = np.frombuffer(stored_embedding_bytes, dtype=np.float32).tolist()
        
        # Calculate cosine similarity
        similarity = cosine_similarity(captured_embedding, stored_embedding)
        
        logger.info(f"Similarity for {reg_number}: {similarity:.4f}")
        
        # Threshold for recognition (adjust as needed)
        THRESHOLD = 0.65
        
        if similarity >= THRESHOLD:
            # Check if already marked today
            c.execute(
                '''
                SELECT COUNT(*) FROM attendance 
                WHERE reg_number = ? 
                AND DATE(timestamp) = DATE('now')
                ''',
                (reg_number,)
            )
            
            if c.fetchone()[0] > 0:
                conn.close()
                return jsonify({
                    "success": False,
                    "message": "Attendance already marked today"
                }), 400
            
            # Mark attendance
            c.execute(
                'INSERT INTO attendance (reg_number, similarity) VALUES (?, ?)',
                (reg_number, similarity)
            )
            
            conn.commit()
            attendance_id = c.lastrowid
            conn.close()
            
            logger.info(f"Attendance marked for {reg_number} (similarity: {similarity:.4f})")
            
            return jsonify({
                "success": True,
                "message": "Attendance marked successfully",
                "match_id": name,
                "distance": similarity,  # Actually similarity, not distance
                "attendanceId": str(attendance_id)
            }), 200
        else:
            conn.close()
            return jsonify({
                "success": False,
                "message": f"Face not recognized. Similarity: {similarity:.2f}, Required: {THRESHOLD:.2f}"
            }), 400
            
    except Exception as e:
        logger.error(f"Error marking attendance: {str(e)}")
        return jsonify({
            "success": False,
            "message": f"Error: {str(e)}"
        }), 500

@app.route('/attendance/mark', methods=['POST'])
def mark_attendance_new():
    """
    New endpoint for marking attendance (matches new API structure)
    """
    try:
        data = request.json
        reg_number = data.get('registrationNumber')
        similarity = data.get('similarity')
        
        if not reg_number or similarity is None:
            return jsonify({
                "success": False,
                "message": "Registration number and similarity required"
            }), 400
        
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        
        # Check if already marked today
        c.execute(
            '''
            SELECT COUNT(*) FROM attendance 
            WHERE reg_number = ? 
            AND DATE(timestamp) = DATE('now')
            ''',
            (reg_number,)
        )
        
        if c.fetchone()[0] > 0:
            conn.close()
            return jsonify({
                "success": False,
                "message": "Attendance already marked today"
            }), 400
        
        # Mark attendance
        c.execute(
            'INSERT INTO attendance (reg_number, similarity) VALUES (?, ?)',
            (reg_number, similarity)
        )
        
        conn.commit()
        attendance_id = c.lastrowid
        conn.close()
        
        logger.info(f"Attendance marked for {reg_number} via new endpoint")
        
        return jsonify({
            "success": True,
            "message": "Attendance marked successfully",
            "attendanceId": str(attendance_id)
        }), 200
        
    except Exception as e:
        logger.error(f"Error marking attendance: {str(e)}")
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

@app.route('/attendance/history/<reg_number>', methods=['GET'])
def get_attendance_history(reg_number):
    """Get attendance history for a user"""
    try:
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        
        c.execute(
            '''
            SELECT id, reg_number, timestamp, similarity, marked
            FROM attendance
            WHERE reg_number = ?
            ORDER BY timestamp DESC
            LIMIT 30
            ''',
            (reg_number,)
        )
        
        records = []
        for row in c.fetchall():
            # Parse timestamp
            timestamp_str = row[2]
            try:
                dt = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
                timestamp_ms = int(dt.timestamp() * 1000)
            except:
                timestamp_ms = 0
            
            records.append({
                'id': str(row[0]),
                'registrationNumber': row[1],
                'timestamp': timestamp_ms,
                'similarity': row[3],
                'marked': bool(row[4])
            })
        
        conn.close()
        
        return jsonify(records), 200
        
    except Exception as e:
        logger.error(f"Error getting history: {str(e)}")
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get database statistics"""
    try:
        conn = sqlite3.connect('attendance.db')
        c = conn.cursor()
        
        c.execute('SELECT COUNT(*) FROM users')
        total_users = c.fetchone()[0]
        
        c.execute('SELECT COUNT(*) FROM attendance')
        total_attendance = c.fetchone()[0]
        
        c.execute('SELECT COUNT(DISTINCT reg_number) FROM attendance WHERE DATE(timestamp) = DATE("now")')
        today_attendance = c.fetchone()[0]
        
        conn.close()
        
        return jsonify({
            "total_users": total_users,
            "total_attendance_records": total_attendance,
            "today_attendance": today_attendance
        }), 200
        
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("=" * 50)
    print("Face Attendance Server Starting...")
    print("Server supports 512D FaceNet embeddings")
    print("Using Cosine Similarity for face matching")
    print("=" * 50)
    
    # Get local IP
    local_ip = get_local_ip()
    port = 5000
    
    print(f"\n🌐 Server IP: {local_ip}:{port}")
    
    # Setup mDNS/Zeroconf service discovery
    zeroconf = Zeroconf()
    
    # Service info for mDNS broadcasting
    service_type = "_faceattend._tcp.local."
    service_name = "FaceAttend-Server._faceattend._tcp.local."
    
    service_info = ServiceInfo(
        type_=SERVICE_TYPE,
        name=instance_name,
        addresses=[socket.inet_aton(ip)],
        port=SERVER_PORT,
        properties={"path": "/"},
        server=f"{socket.gethostname()}.local.",
    )
    
    print(f"📡 Broadcasting mDNS service: {service_name}")
    zeroconf.register_service(service_info)
    print("✅ mDNS service registered successfully")
    print(f"📱 Android app will auto-discover at: http://{local_ip}:{port}")
    print("=" * 50)
    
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
    reg_no = str(data.get("reg_no", "")).strip()
    live_embedding = parse_embedding(data.get("embedding"))

    if not reg_no:
        return jsonify({"success": False, "message": "reg_no is required"}), 400
    if live_embedding is None:
        return jsonify({"success": False, "message": "No valid embedding provided"}), 400

    if reg_no not in store.student_db:
        return jsonify({"success": False, "message": "Registration number not found"}), 404

    stored_embedding = store.student_db[reg_no]
    if len(stored_embedding) != len(live_embedding):
        return jsonify({"success": False, "message": "Embedding dimension mismatch"}), 400

    distance = calculate_distance(live_embedding, stored_embedding)

    if distance < MATCH_THRESHOLD:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_LOG, "a", encoding="utf-8") as file:
            file.write(f"{reg_no},{timestamp},PRESENT\n")

        print(f"Attendance marked: {reg_no} (distance={distance:.4f})")
        return jsonify(
            {
                "success": True,
                "match_id": reg_no,
                "distance": distance,
            }
        )

    print(f"No match for {reg_no} (distance={distance:.4f})")
    return jsonify({"success": False, "message": "Face does not match this registration number"}), 401


if __name__ == "__main__":
    start_mdns_background()
    print(f"Starting Flask WSGI server on 0.0.0.0:{SERVER_PORT}")
    app.run(host="0.0.0.0", port=SERVER_PORT, debug=False, threaded=True)
