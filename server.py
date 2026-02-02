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
    try:
        with open(DATABASE_FILE, 'r') as f:
            student_db = json.load(f)
    except:
        student_db = {} # Handle corrupt file
else:
    student_db = {}

# --- HELPER FUNCTIONS ---
def calculate_distance(emb1, emb2):
    sum_diff = 0
    for i in range(len(emb1)):
        diff = emb1[i] - emb2[i]
        sum_diff += diff * diff
    return math.sqrt(sum_diff)

# --- ROUTES ---

@app.route('/', methods=['GET'])
def health_check():
    """Simple heartbeat endpoint to check connection."""
    return jsonify({"status": "online", "message": "Face Attendance Server Ready"}), 200

@app.route('/register', methods=['POST'])
def register_student():
    try:
        data = request.json
        print(f"📝 Registration Request Received: {data.keys()}") # Debug log

        reg_no = data.get("reg_no")
        embedding = data.get("embedding")

        if not reg_no or not embedding:
            print("❌ Error: Missing reg_no or embedding")
            return jsonify({"error": "Missing data"}), 400

        # Save to memory
        student_db[reg_no] = embedding

        # Save to file
        with open(DATABASE_FILE, 'w') as f:
            json.dump(student_db, f)

        print(f"✅ Registered Student: {reg_no}")
        return jsonify({"success": True})

    except Exception as e:
        print(f"❌ SERVER ERROR during Registration: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    try:
        data = request.json
        live_embedding = data.get("embedding")

        if not live_embedding:
            return jsonify({"error": "No embedding provided"}), 400

        best_match_id = None
        shortest_distance = 10.0

        for reg_no, stored_embedding in student_db.items():
            dist = calculate_distance(live_embedding, stored_embedding)
            if dist < shortest_distance:
                shortest_distance = dist
                best_match_id = reg_no

        if shortest_distance < 1.0:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(ATTENDANCE_LOG, "a") as f:
                f.write(f"{best_match_id},{timestamp},PRESENT\n")

            print(f"✅ Attendance Marked: {best_match_id} (Dist: {shortest_distance:.2f})")
            return jsonify({"success": True, "match_id": best_match_id})
        else:
            print(f"❌ No Match (Dist: {shortest_distance:.2f})")
            return jsonify({"success": False}), 401

    except Exception as e:
        print(f"❌ SERVER ERROR during Attendance: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Host 0.0.0.0 is CRITICAL for phone connection
    print("🚀 Server starting on port 5000...")
    app.run(host='0.0.0.0', port=5000, debug=True)