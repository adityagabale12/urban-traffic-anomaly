"""Start Traffic Anomaly Lab:  python run.py"""

import argparse
import os
import sys
import threading
import webbrowser

if sys.version_info < (3, 10):
    sys.exit("Traffic Anomaly Lab needs Python 3.10 or newer. You have " + sys.version.split()[0])
try:
    import uvicorn

    from traffic_anomaly.api import create_app
except ImportError as e:
    sys.exit(f"Missing package: {e.name}. Run this first:\n\n    pip install -r requirements.txt\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Traffic Anomaly Lab: road incident finder")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open it from a phone on the same Wi-Fi")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://localhost:{args.port}"
    print(f"\n  Traffic Anomaly Lab is at {url}\n  Press Ctrl+C to stop.\n")
    if not args.no_browser and not os.environ.get("CI"):
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")
