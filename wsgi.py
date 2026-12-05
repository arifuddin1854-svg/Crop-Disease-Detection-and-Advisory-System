"""
Production WSGI entry point using Waitress (cross-platform Windows & Linux).

Run locally in production mode:
    python wsgi.py
"""

import os

from waitress import serve

from app import app


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    print(f"Starting CropGuard AI production server on http://{host}:{port}")
    serve(app, host=host, port=port, threads=4)
