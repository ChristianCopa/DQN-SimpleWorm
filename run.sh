#!/bin/bash
set -e

VENV=".venv"
PYTHON="python3"

echo "▶ Checking virtual environment..."

if [ ! -d "$VENV" ]; then
    echo "▶ Creating virtual environment..."
    $PYTHON -m venv $VENV
fi

echo "▶ Activating virtual environment..."
source $VENV/bin/activate

echo "▶ Upgrading pip..."
pip install --upgrade pip

echo "▶ Installing dependencies..."
pip install -r requirements.txt

echo "▶ Running main.py..."
python main.py

echo "▶ Deactivating virtual environment..."
deactivate

echo "▶ Saving current code..."
rm show-files-out.txt
./show-files.sh agent env evaluation training utils config.py main.py -t py > show-files-out.txt

echo "✔ Done."
