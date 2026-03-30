#!/usr/bin/env bash
# ─── SafeVoice — Start Script ───────────────────────────────────────────────
set -e
cd "$(dirname "$0")"

echo "🛡  SafeVoice Women Safety Platform"
echo "──────────────────────────────────────"

# Load .env if present
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
    echo "✅  Loaded .env"
fi

# Check Python version
PYTHON=$(command -v python3 || command -v python)
PY_VER=$($PYTHON --version 2>&1)
echo "🐍  $PY_VER"

# Install dependencies
echo "📦  Installing dependencies..."
$PYTHON -m pip install -r requirements.txt -q

# Train model if not already trained
if [ ! -f ml_models/severity_classifier.pkl ]; then
    echo "🤖  Training ML model (first run)..."
    $PYTHON -c "
from models.text_analysis import retrain_model
result = retrain_model()
if result.get('success'):
    print(f'   ✅  Model trained — CV accuracy: {result[\"accuracy\"]}%')
else:
    print(f'   ⚠️  Training issue: {result.get(\"error\", \"unknown\")}')
"
else
    echo "✅  ML model already trained"
fi

# Start the server
echo ""
echo "🚀  Starting server..."
echo "   User portal:    http://localhost:5000"
echo "   Dashboard:      http://localhost:5000/dashboard"
echo "   SOS:            http://localhost:5000/sos"
echo "   Dataset viewer: http://localhost:5000/dataset"
echo ""

$PYTHON app.py
