#!/bin/bash

VENV=".venv"
PYTHON="python3"

echo "▶ Checking virtual environment..."

if [ ! -d "$VENV" ]; then
    echo "▶ Creating virtual environment..."
    $PYTHON -m venv $VENV
fi

echo "▶ Activating virtual environment..."
source $VENV/bin/activate