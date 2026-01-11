#!/bin/bash
set -e
set -u

PYTHON="python3"

# =========================
# Parameter validation
# =========================

MODEL=""
EPISODES=""
OMIT_DEPS=false
CLEAN=false

# -----------------
# PARSE ARGUMENTS
# -----------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            [[ -z "${2:-}" ]] && { echo "❌ --model requires a value"; exit 1; }
            MODEL="$2"
            shift 2
            ;;
        --episodes)
            [[ -z "${2:-}" ]] && { echo "❌ --episodes requires a value"; exit 1; }
            EPISODES="$2"
            shift 2
            ;;
        --clean)
            CLEAN=true
            shift
            ;;
        --omit-deps)
            OMIT_DEPS=true
            shift
            ;;
        *)
            echo "❌ Unknown argument: $1"
            exit 1
            ;;
    esac
done

# -----------------
# VALIDATIONS
# -----------------
if [[ -z "$MODEL" ]]; then
    echo "❌ --model is required (q | dqn)"
    exit 1
fi

if [[ "$MODEL" != "q" && "$MODEL" != "dqn" ]]; then
    echo "❌ Invalid model: $MODEL (use q or dqn)"
    exit 1
fi

if [[ -n "$EPISODES" ]] && ! [[ "$EPISODES" =~ ^[0-9]+$ ]]; then
    echo "❌ --episodes must be a positive integer"
    exit 1
fi

echo "▶ Model selected: $MODEL"

# -----------------
# SETUP ENVIRONMENT
# -----------------

source setup_venv.sh

if [[ "$OMIT_DEPS" == false ]]; then
    echo "▶ Upgrading pip..."
    $PYTHON -m pip install --upgrade pip

    echo "▶ Installing dependencies..."
    $PYTHON -m pip install -r requirements.txt
fi

# =========================
# Run application
# =========================

MAIN_FILE="main_$MODEL.py"

echo "▶ Main file: $MAIN_FILE"

CMD="$PYTHON $MAIN_FILE"

[[ "$CLEAN" == true ]] && CMD="$CMD --clean"
[[ -n "$EPISODES" ]] && CMD="$CMD --episodes $EPISODES"

echo "▶ Running: $CMD"

$CMD

echo "▶ Deactivating virtual environment..."
deactivate

echo "▶ Saving current code at show-files-out.txt"
rm -f show-files-out.txt
./show-files.sh agent assets env evaluation models training utils config.py main_q.py main_dqn.py -t py > show-files-out.txt

echo "✔ Done."
