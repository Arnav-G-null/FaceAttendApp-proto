# FaceAttendApp-proto — Complete Project Guide

**Author:** Arnav Garg  
**Project Type:** Android + Flask local-network face attendance prototype  
**Last Updated:** March 25, 2026

---

## Table of Contents
1. Project Summary
2. System Workflow
3. Technical Architecture
4. Setup & Installation
5. Running the System
6. API Reference
7. Deployment Notes
8. Troubleshooting
9. Future Enhancements

---

## 1) Project Summary

FaceAttendApp-proto is a local attendance system where a teacher/student uses an Android app to:
- register a face embedding against a registration number,
- mark attendance by matching the live embedding against that same registration number.

The server runs on Flask (WSGI) and advertises itself over mDNS for easier app-side discovery.

### Primary Design Goals
- Keep attendance local and simple.
- Avoid cloud dependency.
- Enforce **physical classroom presence** using hotspot/LAN range limits.
- Reduce proxy attendance by requiring both in-range connectivity and face match.
- Prevent marking attendance for the wrong student by enforcing reg-number-specific matching.
- Make setup practical for labs/classrooms.

---

## 2) System Workflow

### Registration
1. User enters `reg_no` in app.
2. App checks `/check_registration`.
3. If not existing, app captures face embedding.
4. App posts to `/register`.
5. Server stores embedding in `student_embeddings.json`.

### Attendance
1. User enters `reg_no` in app.
2. App captures live embedding.
3. App posts `{reg_no, embedding}` to `/mark_attendance`.
4. Server compares **only** with stored embedding of that `reg_no`.
5. On success, server appends row to `attendance.csv`.

### Proximity Control Model (Anti-Proxy)
- Attendance APIs are reachable only from the classroom hotspot/LAN.
- Students outside hotspot range cannot reliably connect, so they cannot submit attendance remotely.
- This network-level boundary is intentional and should be preserved in deployment.

---

## 3) Technical Architecture

## Android App Layer
- **MainActivity**
  - Server discovery via Android NSD/mDNS.
  - Registration existence checks.
- **SecondActivity**
  - Camera + blink trigger flow.
  - Sends registration/attendance API requests.
- **FaceNet.kt**
  - TFLite model inference for face embeddings.

## Backend Layer
- **Framework:** Flask
- **Runtime:** WSGI (threaded Flask runtime)
- **Service discovery:** Zeroconf/mDNS
- **Storage:**
  - Embeddings: `student_embeddings.json`
  - Attendance log: `attendance.csv`

## Matching Logic
- Parse embedding input safely.
- Validate `reg_no` exists.
- Check vector dimension compatibility.
- Compute Euclidean distance.
- Mark attendance if distance < `MATCH_THRESHOLD`.

---

## 4) Setup & Installation

## Prerequisites
- Python 3.10+
- Android Studio (for mobile app build)
- Android device on same network as server

## Backend setup

```bash
python -m pip install -r requirements.txt
```

Current dependencies:
- `flask`
- `zeroconf`

---

## 5) Running the System

## Start backend

```bash
python server.py
```

Expected startup behavior:
- mDNS announcement for `FaceAttend Server`.
- Flask serving on `0.0.0.0:5000`.

## Run Android app
1. Open project in Android Studio.
2. Configure SDK as needed.
3. Build/install app on device.
4. Keep device and server on same LAN/hotspot.

## Basic validation
- Open `http://<server-ip>:5000/` or `/ping` from browser.
- If reachable, app status should show server connected.

---

## 6) API Reference

## `GET /`
Returns:
```json
{ "status": "FaceAttend server running" }
```

## `GET /ping`
Returns:
```json
{ "status": "PONG" }
```

## `POST /check_registration`
Request:
```json
{ "reg_no": "REG001" }
```
Response:
```json
{ "exists": true }
```

## `POST /register`
Request:
```json
{ "reg_no": "REG001", "embedding": [0.1, -0.02, ...] }
```
Responses include success + embedding dimension, or a descriptive error message.

## `POST /mark_attendance`
Request:
```json
{ "reg_no": "REG001", "embedding": [0.08, -0.03, ...] }
```
Success:
```json
{ "success": true, "match_id": "REG001", "distance": 0.29 }
```
Failure examples:
- `reg_no is required`
- `Registration number not found`
- `Embedding dimension mismatch`
- `Face does not match this registration number`

---

## 7) Deployment Notes

## Recommended classroom setup
- Host server on teacher laptop/mini PC.
- Use reliable dedicated router or stable campus WiFi.
- Keep power/network stable during attendance window.
- Prefer a teacher-controlled hotspot/router scoped to classroom area to enforce proximity policy.
- Avoid internet exposure (no public tunneling/port-forwarding) if anti-proxy is required.

## Tunable parameters
- `MATCH_THRESHOLD` controls strictness.
  - Lower = stricter
  - Higher = more permissive

Example:
```bash
MATCH_THRESHOLD=0.85 python server.py
```

---

## 8) Troubleshooting

## App shows server disconnected
- Verify same network.
- Check firewall for port 5000.
- Try opening `http://<server-ip>:5000/ping` manually.

## Proxy attendance concern
- Confirm students are using the classroom hotspot/LAN only.
- Ensure server is not reachable from external/public network.
- Keep hotspot physically near classroom to enforce practical range boundary.

## Registration works, attendance fails
- Ensure entered reg number is exact.
- Re-register face in better lighting.
- Check dimension mismatch errors in server logs.

## Wrong identity gets marked
- Current logic is reg-number strict. If you still see mismatch:
  - re-register that student,
  - reduce `MATCH_THRESHOLD`.

## Android build issues in CI/container
- Configure Android SDK path in `local.properties`.
- Or set `ANDROID_HOME` in environment.

---

## 9) Future Enhancements

- Add SQLite/PostgreSQL instead of JSON file store.
- Add admin dashboard for attendance export/filtering.
- Add duplicate-entry prevention window (e.g., one mark per day).
- Add optional multi-sample registration for each student.
- Add signed API auth between app and server.

---

If you want, next step I can add:
1) a one-command startup script, and  
2) a sample `.env` file with recommended threshold presets.
