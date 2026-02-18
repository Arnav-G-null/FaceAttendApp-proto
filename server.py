from flask import Flask, request, jsonify
import numpy as np
import sqlite3
from datetime import datetime
import logging
from zeroconf import ServiceInfo, Zeroconf
import socket

app = Flask(__name__)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database setup
def init_db():
    conn = sqlite3.connect('attendance.db')
    c = conn.cursor()
    
    # Users table - stores face embeddings
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            reg_number TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            embedding BLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Attendance table
    c.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reg_number TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            similarity REAL,
            marked BOOLEAN DEFAULT 1,
            FOREIGN KEY (reg_number) REFERENCES users(reg_number)
        )
    ''')
    
    conn.commit()
    conn.close()
    logger.info("Database initialized successfully")

init_db()

# Helper function: Calculate cosine similarity
def cosine_similarity(embedding1, embedding2):
    """
    Calculate cosine similarity between two embeddings
    Returns value between -1 and 1, where 1 means identical
    """
    embedding1 = np.array(embedding1, dtype=np.float32)
    embedding2 = np.array(embedding2, dtype=np.float32)
    
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(dot_product / (norm1 * norm2))

def get_local_ip():
    """Get the local IP address of the machine"""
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

@app.route('/ping', methods=['GET'])
def ping():
    """Health check endpoint"""
    return jsonify({"status": "ok", "message": "Server is running"}), 200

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
        service_type,
        service_name,
        addresses=[socket.inet_aton(local_ip)],
        port=port,
        properties={b'path': b'/'},
        server=f"{socket.gethostname()}.local."
    )
    
    print(f"📡 Broadcasting mDNS service: {service_name}")
    zeroconf.register_service(service_info)
    print("✅ mDNS service registered successfully")
    print(f"📱 Android app will auto-discover at: http://{local_ip}:{port}")
    print("=" * 50)
    
    try:
        app.run(host='0.0.0.0', port=port, debug=True, use_reloader=False)
    finally:
        print("\n🛑 Shutting down mDNS service...")
        zeroconf.unregister_service(service_info)
        zeroconf.close()
        print("✅ Server stopped cleanly")
