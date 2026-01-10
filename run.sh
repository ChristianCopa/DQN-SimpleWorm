#!/bin/bash
set -e
set -u

VENV=".venv"
PYTHON="python3"

# =========================
# Parameter validation
# =========================

OMIT_DEEPS=false

if [[ "$1" == "dqn" ]]; then
    MAIN_FILE="main_dqn.py"
elif [[ "$1" == "q" ]]; then
    MAIN_FILE="main.py"
else
    echo "✖ Error: missing parameter."
    echo "Usage: ./run.sh [dqn|q]"
    exit 1
fi

if [[ "${2:-}" == "--omit-deeps" ]]; then
    OMIT_DEEPS=true
fi

echo "▶ System selected: ${1:-}"
echo "▶ Main file: $MAIN_FILE"

source setup_venv.sh

if [[ "$OMIT_DEEPS" == false ]]; then
    echo "▶ Upgrading pip..."
    $PYTHON -m pip install --upgrade pip

    echo "▶ Installing dependencies..."
    $PYTHON -m pip install -r requirements.txt
fi

# =========================
# Run application
# =========================
echo "▶ Running $MAIN_FILE..."
$PYTHON $MAIN_FILE

echo "▶ Deactivating virtual environment..."
deactivate

echo "▶ Saving current code..."
rm -f show-files-out.txt
./show-files.sh agent env evaluation training utils config.py main.py main_dqn.py -t py > show-files-out.txt

echo "✔ Done."
