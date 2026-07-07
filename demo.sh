#!/usr/bin/env bash
# Demo script for the Product Attribute Extraction API.
# Record your terminal running this script (asciinema, OBS, or your OS's
# built-in screen recorder) for the "short demo recording" deliverable.
set -e

echo "1) Building the labeled dataset..."
(cd data && python3 build_dataset.py)

echo
echo "2) Training the attribute extraction models..."
(cd src && python3 train.py)

echo
echo "3) Running evaluation (rules-only vs ml-only vs ensemble)..."
(cd src && python3 evaluate.py)

echo
echo "4) Starting the API server in the background..."
cd src
setsid nohup uvicorn api:app --host 0.0.0.0 --port 8000 > /tmp/api.log 2>&1 < /dev/null &
cd ..
sleep 3

echo
echo "5) Calling POST /extract with a brand-new, unseen description..."
curl -s -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "A gorgeous burgundy velvet gown with a plunging v neckline, long sleeves, and a dramatic side slit"}' \
  | python3 -m json.tool

echo
echo "Demo complete. API is running at http://localhost:8000 (docs at /docs)."
