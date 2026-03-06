#!/bin/bash
set -e

DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR"

# Build config
echo "Building config..."
python3 manage.py build --output config.yaml

# Start llama-swap in background
echo "Starting llama-swap..."
llama-swap --config config.yaml &
LLAMA_PID=$!

# Wait for health check
echo "Waiting for server..."
for i in $(seq 1 30); do
    if curl -sf http://localhost:8080/health > /dev/null 2>&1; then
        echo "Server ready."
        break
    fi
    if ! kill -0 $LLAMA_PID 2>/dev/null; then
        echo "Error: llama-swap exited unexpectedly"
        exit 1
    fi
    sleep 1
done

# Check if health check passed
if ! curl -sf http://localhost:8080/health > /dev/null 2>&1; then
    echo "Error: server did not become healthy in 30s"
    kill $LLAMA_PID 2>/dev/null
    exit 1
fi

# Launch TUI monitor (it will kill the server on exit)
python3 manage.py monitor --server-pid $LLAMA_PID

# Fallback cleanup if monitor didn't kill the server
if kill -0 $LLAMA_PID 2>/dev/null; then
    echo "Stopping server..."
    kill $LLAMA_PID
    wait $LLAMA_PID 2>/dev/null
fi

echo "Done."
