# FaceAttendApp-proto

Android + local network face attendance prototype with Flask (WSGI) backend and mDNS-based server discovery.

## 🎯 Overview
FaceAttendApp-proto is a classroom attendance system where:
- the **Android app** captures a face embedding,
- the **local Flask server** stores embeddings at registration time,
- attendance is marked only when the captured face matches the **entered registration number**.

The app discovers the server using mDNS (`_faceattend._tcp`) so students and teachers do not need to type IP addresses manually.

## ✨ Current Features
- ✅ **Classroom-range attendance boundary via hotspot/LAN** (only devices connected in-range can reach server)
- ✅ **Anti-proxy by proximity**: students outside classroom hotspot range cannot submit attendance
- ✅ Registration-number-based attendance verification (no cross-student nearest-neighbor marking)
- ✅ Local JSON embedding store (`student_embeddings.json`)
- ✅ Attendance log export in CSV (`attendance.csv`)
- ✅ Android mDNS server discovery support
- ✅ Offline/local-network operation (no cloud requirement)
- ✅ Status-aware Android networking (reads JSON from both success and error responses)

## 🧱 Project Structure

```text
FaceAttendApp-proto/
├── app/                                # Android application module
│   └── src/main/java/com/example/newapp/
│       ├── MainActivity.kt             # Entry screen + server discovery + reg check
│       ├── SecondActivity.kt           # Camera + register/attendance API calls
│       ├── FaceNet.kt                  # TFLite embedding extraction
│       └── AppServerConfig.kt          # Server defaults and service constants
├── server.py                           # Flask WSGI backend + mDNS advertisement
├── requirements.txt                    # Python backend dependencies
└── PROJECT_GUIDE.md                    # Full setup and operational guide
```

## 🚀 Quick Start

### 1) Start the backend server

```bash
python -m pip install -r requirements.txt
python server.py
```

Expected startup output includes:
- mDNS announcement line
- Flask server listening on `0.0.0.0:5000`

### 2) Run the Android app
- Open project in Android Studio.
- Ensure device and server are on same WiFi/LAN/hotspot.
- Build and install app.

### 3) Registration flow
1. Enter registration number.
2. Tap **Register**.
3. Blink when prompted.
4. App sends `{ reg_no, embedding }` to `/register`.

### 4) Attendance flow
1. Enter the same registration number.
2. Tap **Mark Attendance**.
3. Blink when prompted.
4. App sends `{ reg_no, embedding }` to `/mark_attendance`.

Attendance is marked only if the face matches that specific registration number.

### 🔒 Classroom-Only Attendance Enforcement (Important)
- The system is designed to run on a **teacher-controlled hotspot/local network**.
- Only phones physically inside hotspot coverage can connect to the server and call attendance APIs.
- This creates a practical classroom boundary and helps block remote/proxy attempts from outside range.
- Combined with face verification, this gives two-layer control: **network proximity + identity check**.

## 🔌 Backend API (Current)

### `GET /`
Health indicator.

### `GET /ping`
Connectivity check used by app status indicator.

### `POST /check_registration`
Request:
```json
{ "reg_no": "22BCS123" }
```
Response:
```json
{ "exists": true }
```

### `POST /register`
Request:
```json
{ "reg_no": "22BCS123", "embedding": [0.12, -0.03, ...] }
```
Response:
```json
{ "success": true, "dimension": 512 }
```

### `POST /mark_attendance`
Request:
```json
{ "reg_no": "22BCS123", "embedding": [0.09, -0.01, ...] }
```
Success response:
```json
{ "success": true, "match_id": "22BCS123", "distance": 0.34 }
```
Failure response example:
```json
{ "success": false, "message": "Face does not match this registration number" }
```

## ⚙️ Configuration
Via environment variables:
- `PORT` (default: `5000`)
- `MATCH_THRESHOLD` (default: `1.0`)

Example:
```bash
MATCH_THRESHOLD=0.85 PORT=5000 python server.py
```

## 🛠️ Troubleshooting

### Server discovered but registration/attendance fails
- Confirm server and phone are on same network.
- Check `MATCH_THRESHOLD` is not too strict.
- Verify that registration exists before attendance.

### Wrong face marked issue
- Current implementation is strict by `reg_no`.
- If mismatch still occurs, re-register that student in good lighting.

### Proxy attempts from outside classroom
- Ensure server is exposed only on teacher hotspot/classroom LAN (not public internet).
- Do not port-forward attendance server to WAN.
- Students must be connected to the in-class network to mark attendance.

### Android build fails in headless environment
- Set Android SDK in `local.properties` or `ANDROID_HOME`.

## 📄 Documentation
- `PROJECT_GUIDE.md` — complete installation, architecture, deployment notes, and troubleshooting.

## 👨‍💻 Author
Arnav Garg
