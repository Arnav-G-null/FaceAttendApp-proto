from flask import Flask, request, jsonify
import json
import os
import datetime
import math

app = Flask(__name__)

# CONFIG
DATABASE_FILE = "student_embeddings.json"
ATTENDANCE_LOG = "attendance.csv"

# Load existing database
if os.path.exists(DATABASE_FILE):
    with open(DATABASE_FILE, 'r') as f:
        student_db = json.load(f)
else:
    student_db = {}

def calculate_distance(emb1, emb2):
    """Euclidean distance between two 128-D vectors"""
    sum_diff = 0
    for i in range(len(emb1)):
        diff = emb1[i] - emb2[i]
        sum_diff += diff * diff
    return math.sqrt(sum_diff)

@app.route('/ping', methods=['GET'])
def ping():
    return "PONG", 200

@app.route('/check_registration', methods=['POST'])
def check_registration():
    data = request.get_json()
    reg_no = data.get('reg_no')

    if not reg_no:
        return jsonify({'error': 'Registration number is required'}), 400

    exists = reg_no in student_db
    return jsonify({'exists': exists})

@app.route('/register', methods=['POST'])
def register_student():
    """Receives an embedding and saves it mapped to a Reg No."""
    data = request.json
    reg_no = data.get("reg_no")
    embedding = data.get("embedding") # List of 128 floats

    if not reg_no or not embedding:
        return jsonify({"error": "Missing data"}), 400

    # Save to memory and file
    student_db[reg_no] = embedding
    with open(DATABASE_FILE, 'w') as f:
        json.dump(student_db, f)

    print(f"✅ Registered Student: {reg_no}")
    return jsonify({"success": True})

@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    """Receives a live embedding and finds the closest match."""
    data = request.json
    live_embedding = data.get("embedding")
    
    if not live_embedding:
        return jsonify({"error": "No embedding provided"}), 400

    best_match_id = None
    shortest_distance = 10.0 # Start with a high number

    # Compare against ALL registered students
    for reg_no, stored_embedding in student_db.items():
        dist = calculate_distance(live_embedding, stored_embedding)
        if dist < shortest_distance:
            shortest_distance = dist
            best_match_id = reg_no

    # MATCH THRESHOLD (Adjust if needed, 0.8 to 1.0 is standard for FaceNet)
    if shortest_distance < 1.0: 
        # Log attendance
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_LOG, "a") as f:
            f.write(f"{best_match_id},{timestamp},PRESENT\n")
            
        print(f"✅ Attendance Marked: {best_match_id} (Dist: {shortest_distance:.2f})")
        return jsonify({
            "success": True, 
            "match_id": best_match_id,
            "distance": shortest_distance
        })
    else:
        print(f"❌ No Match Found. Closest was {best_match_id} (Dist: {shortest_distance:.2f})")
        return jsonify({"success": False, "message": "Face not recognized"}), 401

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)