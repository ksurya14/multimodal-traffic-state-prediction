#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# From Sight to Insight — Docker runner
# Group 20 — Visionaries | MSML640 Spring 2026
#
# Usage:
#   bash docker-run.sh                  # build + launch dashboard
#   bash docker-run.sh dashboard        # launch dashboard
#   bash docker-run.sh train            # run full B1-B5 training pipeline
#   bash docker-run.sh sigma            # run sigma sensitivity (sigma=10,15,20)
#   bash docker-run.sh ablation         # run full B1-B5 ablation comparison
#   bash docker-run.sh all              # train + sigma + ablation in sequence
#   bash docker-run.sh shell            # interactive bash shell
#   bash docker-run.sh build            # force rebuild image
# ─────────────────────────────────────────────────────────────────────────────

IMAGE="traffic-pred-group20"
CONTAINER="traffic-pred-run"
MODE="${1:-dashboard}"

echo "============================================================"
echo "  From Sight to Insight -- Group 20 -- MSML640 Spring 2026"
echo "  Mode: $MODE"
echo "============================================================"

# Build image if not already built
if [[ "$(docker images -q $IMAGE 2>/dev/null)" == "" ]]; then
    echo ""
    echo "Building Docker image (first run, ~5 min)..."
    docker build -t $IMAGE .
    if [ $? -ne 0 ]; then
        echo "ERROR: Docker build failed. Is Docker Desktop running?"
        exit 1
    fi
    echo "Build complete."
fi

# Remove old container if exists
docker rm -f $CONTAINER 2>/dev/null

# Shared volume mounts — outputs and dataset are mounted from host
# so checkpoints and parquet files persist across runs
VOLUMES="-v $(pwd)/outputs:/app/outputs -v $(pwd)/dataset:/app/dataset"

# Suppress numpy/torch version warnings
ENV_VARS="-e PYTHONWARNINGS=ignore::UserWarning -e PYTHONWARNINGS=ignore::DeprecationWarning -e NUMPY_DISABLE_V2=1"

case "$MODE" in

  dashboard)
    echo ""
    echo "Starting Streamlit dashboard..."
    echo "Open browser at: http://localhost:8501"
    echo "Press Ctrl+C to stop."
    echo ""
    docker run --rm \
        --name $CONTAINER \
        -p 8501:8501 \
        $VOLUMES \
        $ENV_VARS \
        $IMAGE \
        streamlit run dashboard/app.py \
            --server.address=0.0.0.0 \
            --server.port=8501 \
            --server.headless=true
    ;;

  train)
    echo ""
    echo "Running full B1-B5 training pipeline..."
    echo "Cached results will be used if checkpoints already exist."
    echo "Use --force_train flag inside container to retrain from scratch."
    echo ""
    docker run --rm \
        --name $CONTAINER \
        $VOLUMES \
        $ENV_VARS \
        $IMAGE \
        python run_all.py \
            --skip_download \
            --skip_parse \
            --skip_bdd \
            --use_combined \
            --epochs 10
    ;;

  sigma)
    echo ""
    echo "Running sigma sensitivity analysis (sigma = 10, 15, 20)..."
    echo "Uses cached results if already computed."
    echo ""
    docker run --rm \
        --name $CONTAINER \
        $VOLUMES \
        $ENV_VARS \
        $IMAGE \
        python sigma_sensitivity.py --epochs 5
    ;;

  ablation)
    echo ""
    echo "Running full B1-B5 ablation comparison..."
    echo ""
    docker run --rm \
        --name $CONTAINER \
        $VOLUMES \
        $ENV_VARS \
        $IMAGE \
        python scripts/run_ablation.py \
            --config configs/config.yaml \
            --variants B1 B2 B3 B4 B5
    ;;

  all)
    echo ""
    echo "Running full pipeline: train + sigma + ablation, then launching dashboard..."
    echo "Open browser at: http://localhost:8501 once pipeline completes."
    echo ""
    docker run --rm \
        --name $CONTAINER \
        -p 8501:8501 \
        $VOLUMES \
        $ENV_VARS \
        $IMAGE \
        bash -c "
            echo '=== STEP 1: Training B1-B5 ===' &&
            python run_all.py --skip_download --skip_parse --skip_bdd --use_combined --epochs 10 &&
            echo '=== STEP 2: Sigma Sensitivity ===' &&
            python sigma_sensitivity.py --epochs 5 &&
            echo '=== STEP 3: Full Ablation Comparison ===' &&
            python scripts/run_ablation.py --config configs/config.yaml --variants B1 B2 B3 B4 B5 &&
            echo '=== ALL DONE. Launching dashboard on :8501 ===' &&
            streamlit run dashboard/app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true
        "
    ;;

  shell)
    echo ""
    echo "Starting interactive shell inside container..."
    docker run -it --rm \
        --name $CONTAINER \
        $VOLUMES \
        $IMAGE \
        bash
    ;;

  build)
    echo ""
    echo "Force rebuilding Docker image from scratch..."
    docker build --no-cache -t $IMAGE .
    echo "Rebuild complete."
    ;;

  *)
    echo ""
    echo "Unknown mode: '$MODE'"
    echo ""
    echo "Available modes:"
    echo "  dashboard  - Launch Streamlit dashboard (default)"
    echo "  train      - Run full B1-B5 training pipeline"
    echo "  sigma      - Run sigma sensitivity (sigma=10,15,20)"
    echo "  ablation   - Run full B1-B5 ablation comparison"
    echo "  all        - Run train + sigma + ablation in sequence"
    echo "  shell      - Interactive bash shell for debugging"
    echo "  build      - Force rebuild Docker image"
    echo ""
    echo "Usage: bash docker-run.sh [mode]"
    exit 1
    ;;

esac