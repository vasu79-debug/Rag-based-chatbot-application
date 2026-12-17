#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================================="
echo "📋 Starting Demo 8: Autonomous Planner-Executive Agent"
echo "=========================================================="

# Use demo6c's .venv if local .venv does not exist yet
if [ -d "$DIR/backend/.venv" ]; then
  PYTHON_BIN="$DIR/backend/.venv/bin/python"
elif [ -d "$DIR/../demo6c-agentic-chatbot/backend/.venv" ]; then
  PYTHON_BIN="$DIR/../demo6c-agentic-chatbot/backend/.venv/bin/python"
else
  python3 -m venv "$DIR/backend/.venv"
  "$DIR/backend/.venv/bin/pip" install --upgrade pip
  "$DIR/backend/.venv/bin/pip" install -r "$DIR/backend/requirements.txt"
  PYTHON_BIN="$DIR/backend/.venv/bin/python"
fi

echo "Starting Backend (FastAPI on http://127.0.0.1:8011)..."
(cd "$DIR/backend" && exec "$PYTHON_BIN" -m uvicorn main:app --host 0.0.0.0 --port 8011 --reload) &
BACKEND_PID=$!

echo "Starting Frontend (Vite React on http://127.0.0.1:5179)..."
cd "$DIR/frontend"
if [ ! -d "node_modules" ]; then
  npm install
fi
npm run dev &
FRONTEND_PID=$!

echo ""
echo "🚀 Demo 8 is running!"
echo "👉 Frontend UI: http://localhost:5179"
echo "👉 API Docs:    http://localhost:8011/docs"
echo "Press Ctrl+C to stop both servers."

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null || true; exit 0" SIGINT SIGTERM EXIT
wait
