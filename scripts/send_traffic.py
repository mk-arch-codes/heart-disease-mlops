"""Send real patients from the dataset to the API, so the Grafana graphs move.

Run: python scripts/send_traffic.py http://<host> [count]
"""

import csv
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = sys.argv[1].rstrip("/") + "/predict"
COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 200
ROWS = list(csv.DictReader(open(Path(__file__).parents[1] / "data/processed/heart.csv")))

bands: dict[str, int] = {}
for i in range(COUNT):
    row = random.choice(ROWS)
    patient = {k: (float(v) if v else None) for k, v in row.items() if k != "target"}
    patient = {k: int(v) if v is not None and v.is_integer() and k != "oldpeak" else v
               for k, v in patient.items()}  # fmt: skip
    if i % 25 == 0:
        patient["age"] = 500  # a few bad requests, so the error panel is not empty
    req = urllib.request.Request(
        URL, json.dumps(patient).encode(), {"content-type": "application/json"}
    )
    try:
        band = json.load(urllib.request.urlopen(req, timeout=10))["risk_band"]
    except urllib.error.HTTPError as e:
        band = f"http_{e.code}"
    bands[band] = bands.get(band, 0) + 1
    time.sleep(0.05)
print(bands)
