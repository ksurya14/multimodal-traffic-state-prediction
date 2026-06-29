# ─────────────────────────────────────────────────────────────────────────────
# From Sight to Insight — Docker runner (PowerShell)
# Group 20 — Visionaries | MSML640 Spring 2026
#
# Usage (run from project root in PowerShell):
#   .\docker-run.ps1               # build + launch dashboard
#   .\docker-run.ps1 dashboard     # launch dashboard
#   .\docker-run.ps1 train         # run full B1-B5 training pipeline
#   .\docker-run.ps1 sigma         # run sigma sensitivity (sigma=10,15,20)
#   .\docker-run.ps1 ablation      # run full B1-B5 ablation comparison
#   .\docker-run.ps1 all           # train + sigma + ablation + dashboard
#   .\docker-run.ps1 shell         # interactive shell inside container
#   .\docker-run.ps1 build         # force rebuild Docker image
# ─────────────────────────────────────────────────────────────────────────────

param(
    [string]$Mode = "dashboard"
)

$IMAGE     = "traffic-pred-group20"
$CONTAINER = "traffic-pred-run"
$PWD_PATH  = (Get-Location).Path

Write-Host "============================================================"
Write-Host "  From Sight to Insight -- Group 20 -- MSML640 Spring 2026"
Write-Host "  Mode: $Mode"
Write-Host "============================================================"

# Build image if not already built
$imageExists = docker images -q $IMAGE 2>$null
if (-not $imageExists) {
    Write-Host ""
    Write-Host "Building Docker image (first run, ~5 min)..."
    docker build -t $IMAGE .
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Docker build failed. Is Docker Desktop running?"
        exit 1
    }
    Write-Host "Build complete."
}

# Remove old container if exists
docker rm -f $CONTAINER 2>$null

# Volume mounts
$VOLS = @(
    "-v", "${PWD_PATH}/outputs:/app/outputs",
    "-v", "${PWD_PATH}/dataset:/app/dataset"
)

# Env vars — suppress numpy/torch warnings
$ENV = @(
    "-e", "PYTHONWARNINGS=ignore::UserWarning",
    "-e", "NUMPY_DISABLE_V2=1"
)

switch ($Mode) {

    "dashboard" {
        Write-Host ""
        Write-Host "Starting Streamlit dashboard..."
        Write-Host "Open browser at: http://localhost:8501"
        Write-Host "Press Ctrl+C to stop."
        Write-Host ""
        docker run --rm `
            --name $CONTAINER `
            -p 8501:8501 `
            @VOLS `
            @ENV `
            $IMAGE `
            streamlit run dashboard/app.py `
                --server.address=0.0.0.0 `
                --server.port=8501 `
                --server.headless=true
    }

    "train" {
        Write-Host ""
        Write-Host "Running full B1-B5 training pipeline..."
        Write-Host "Cached results will be used if checkpoints already exist."
        Write-Host ""
        docker run --rm `
            --name $CONTAINER `
            @VOLS `
            @ENV `
            $IMAGE `
            python run_all.py `
                --skip_download `
                --skip_parse `
                --skip_bdd `
                --use_combined `
                --epochs 10
    }

    "sigma" {
        Write-Host ""
        Write-Host "Running sigma sensitivity analysis (sigma = 10, 15, 20)..."
        Write-Host "Uses cached results if already computed."
        Write-Host ""
        docker run --rm `
            --name $CONTAINER `
            @VOLS `
            @ENV `
            $IMAGE `
            python sigma_sensitivity.py --epochs 5
    }

    "ablation" {
        Write-Host ""
        Write-Host "Running full B1-B5 ablation comparison..."
        Write-Host ""
        docker run --rm `
            --name $CONTAINER `
            @VOLS `
            @ENV `
            $IMAGE `
            python scripts/run_ablation.py `
                --config configs/config.yaml `
                --variants B1 B2 B3 B4 B5
    }

    "all" {
        Write-Host ""
        Write-Host "Running full pipeline: train + sigma + ablation, then launching dashboard..."
        Write-Host "Open browser at http://localhost:8501 once pipeline completes."
        Write-Host ""

        Write-Host "=== STEP 1: Training B1-B5 ==="
        docker run --rm --name "${CONTAINER}_train" @VOLS @ENV $IMAGE `
            python run_all.py --skip_download --skip_parse --skip_bdd --use_combined --epochs 10

        Write-Host ""
        Write-Host "=== STEP 2: Sigma Sensitivity ==="
        docker run --rm --name "${CONTAINER}_sigma" @VOLS @ENV $IMAGE `
            python sigma_sensitivity.py --epochs 5

        Write-Host ""
        Write-Host "=== STEP 3: Full Ablation Comparison ==="
        docker run --rm --name "${CONTAINER}_ablation" @VOLS @ENV $IMAGE `
            python scripts/run_ablation.py --config configs/config.yaml --variants B1 B2 B3 B4 B5

        Write-Host ""
        Write-Host "=== ALL DONE. Launching dashboard on :8501 ==="
        docker run --rm `
            --name $CONTAINER `
            -p 8501:8501 `
            @VOLS `
            @ENV `
            $IMAGE `
            streamlit run dashboard/app.py `
                --server.address=0.0.0.0 `
                --server.port=8501 `
                --server.headless=true
    }

    "shell" {
        Write-Host ""
        Write-Host "Starting interactive shell inside container..."
        docker run -it --rm `
            --name $CONTAINER `
            @VOLS `
            $IMAGE `
            bash
    }

    "build" {
        Write-Host ""
        Write-Host "Force rebuilding Docker image from scratch..."
        docker build --no-cache -t $IMAGE .
        Write-Host "Rebuild complete."
    }

    default {
        Write-Host ""
        Write-Host "Unknown mode: '$Mode'"
        Write-Host ""
        Write-Host "Available modes:"
        Write-Host "  dashboard  - Launch Streamlit dashboard (default)"
        Write-Host "  train      - Run full B1-B5 training pipeline"
        Write-Host "  sigma      - Run sigma sensitivity (sigma=10,15,20)"
        Write-Host "  ablation   - Run full B1-B5 ablation comparison"
        Write-Host "  all        - Train + sigma + ablation + launch dashboard"
        Write-Host "  shell      - Interactive bash shell for debugging"
        Write-Host "  build      - Force rebuild Docker image"
        Write-Host ""
        Write-Host "Usage: .\docker-run.ps1 [mode]"
        exit 1
    }
}