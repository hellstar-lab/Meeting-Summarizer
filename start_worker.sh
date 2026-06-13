#!/bin/bash
echo "Starting Backend Worker (PDF Submission Mode)..."
while true; do
    echo "[Monitor] Launching backend_worker.py..."
    python backend_worker.py
    echo "[Monitor] Worker exited. Restarting in 5s..."
    sleep 5
done
