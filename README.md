# FaceAttendApp-proto

## Run the FastAPI server (Windows)

From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
py server.py
```

Server listens on `0.0.0.0:5000` and publishes mDNS as `_faceattend._tcp.local.`.

## Quick verification

```powershell
py -c "import inspect,server; print(inspect.getsourcefile(server))"
curl http://127.0.0.1:5000/ping
```

Expected ping response: `"PONG"`.

## If you still see `ModuleNotFoundError: No module named 'flask'`

That means you are running an **older `server.py`** from a different folder.
This repository's `server.py` imports **FastAPI**, not Flask.

Run these checks:

```powershell
Get-Location
Get-Content .\server.py -TotalCount 20
```

The top of file should include:

```python
from fastapi import FastAPI
```

If it still shows `from flask import ...`, copy/update this repo's `server.py` and rerun.
