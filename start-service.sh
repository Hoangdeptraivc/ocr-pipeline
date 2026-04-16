#!/bin/bash
# start_services.sh - Runs the application with a 3-stage dynamic routing pipeline.

# ==============================================================================
#  CONFIGURATION
# ==============================================================================
# Ensure these environment variables are correctly set for your system
# export CELERY_BROKER_URL="amqp://guest:guest@210.86.231.95:5672//"
export CELERY_BROKER_URL="amqp://guest:guest@localhost:5672//"
export CELERY_RESULT_BACKEND="db+postgresql://celery_user:tryAndTouchThisBitch@localhost:5432/celery_results"
echo "Using CELERY_BROKER_URL: $CELERY_BROKER_URL"
echo "Using CELERY_RESULT_BACKEND: $CELERY_RESULT_BACKEND"  
# --- Worker Configuration (Simplified for the new architecture) ---
# You now only need to define the number of workers for each STAGE of the pipeline.

# For the lightweight I/O-bound preparation/routing task. Can be higher.
DEFAULT_PREPARE_WORKERS=1

# For the heavyweight GPU-bound processing task.
# This single pool of workers will handle ALL flow types (gov, cv, dynamic).
# Set this to the number of GPUs you want to utilize.
DEFAULT_PROCESS_WORKERS=1

# For the lightweight network-bound webhook task. Can be higher.
DEFAULT_WEBHOOK_WORKERS=1

# For the database operations (saving results)
DEFAULT_DB_WORKERS=1

# For the verify queue task (waits for process_queue to finish)
DEFAULT_VERIFY_WORKERS=1

# --- Concurrency Settings ---
# Concurrency for lightweight, I/O-bound tasks.
CPU_CONCURRENCY=1

# Concurrency for heavyweight, GPU-bound tasks.
# MUST BE 1 to ensure one process per worker has exclusive access to a GPU.
GPU_CONCURRENCY=1

# --- Environment Setup ---
CONDA_PATH="/home/hoangnv/anaconda3/condabin/conda"
CONDA_ENV_NAME="ocr"
PROJECT_DIR="/home/hoangnv/OCR_CELERY"

# ==============================================================================
#  APPLICATION STARTUP
# ==============================================================================
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"

echo "Activating Conda environment: $CONDA_ENV_NAME"
# Use a more robust way to activate conda
if [ -f "$(dirname "$CONDA_PATH")/../etc/profile.d/conda.sh" ]; then
    source "$(dirname "$CONDA_PATH")/../etc/profile.d/conda.sh"
else
    echo "Error: conda.sh not found. Check your Conda installation."
    exit 1
fi

for i in {1..30}; do
  if pg_isready -h localhost -p 5432 -U celery_user -d celery_results --timeout=1; then
    echo "PostgreSQL is ready!"
    break
  fi
  echo "PostgreSQL not ready yet, waiting 5 seconds... (Attempt $i/30)"
  sleep 5
done

# Check if we broke the loop because Postgres is ready, or if we timed out
if ! pg_isready -h localhost -p 5432 -U celery_user -d celery_results --timeout=1; then
  echo "Error: Timed out waiting for PostgreSQL to start." >&2
  exit 1
fi


conda activate "$CONDA_ENV_NAME"
if [ $? -ne 0 ]; then echo "Error: Failed to activate Conda env '$CONDA_ENV_NAME'."; exit 1; fi

cd "$PROJECT_DIR" || { echo "Error: Could not change to project directory $PROJECT_DIR"; exit 1; }

# --- Service Functions (Unchanged) ---

start_fastapi_server() {
    local log_file="$LOG_DIR/api_server_$(date +%Y%m%d_%H%M%S).log";
    echo "Starting FastAPI API Server on port 9090..."
    # Use the python executable from the activated environment for robustness
    nohup /home/hoangnv/anaconda3/envs/ocr/bin/uvicorn app.main_celery:app --host 0.0.0.0 --port 9090 > "$log_file" 2>&1 &
    echo "FastAPI server started. Log: $log_file. PID: $!"
}

start_detectron2_service() {
    local log_file="$LOG_DIR/detectron2_service_$(date +%Y%m%d_%H%M%S).log";
    echo "Starting Detectron2 Microservice on port 8003..."
    # Start single Detectron2 service that all workers will share
    nohup /home/hoangnv/anaconda3/envs/ocr/bin/uvicorn app.detectron2_api:app --host 0.0.0.0 --port 8003 > "$log_file" 2>&1 &
    echo "Detectron2 service started. Log: $log_file. PID: $!"
    echo "This single instance (1.3GB vRAM) will serve all $DEFAULT_PROCESS_WORKERS worker(s)."
}

start_celery_workers() {
    local queue_name=$1; local num_workers=$2; local concurrency=$3
    if [ "$num_workers" -eq 0 ]; then
        echo "Skipping workers for queue '$queue_name' (count is 0)."
        return
    fi
    echo "Starting $num_workers worker(s) for queue: '$queue_name' (Concurrency: $concurrency)"
    for ((i=1; i<=num_workers; i++)); do
        local worker_hostname="${queue_name}_worker_${i}@%h";
        local log_file="$LOG_DIR/${queue_name}_worker_${i}_$(date +%Y%m%d_%H%M%S).log"
        # Use the celery executable from the activated environment
        /home/hoangnv/anaconda3/envs/ocr/bin/celery -A app.celery_app worker --loglevel=INFO --queues="$queue_name" --hostname="$worker_hostname" --concurrency="$concurrency" --logfile="$log_file" --detach
        echo "  -> Worker $i for queue '$queue_name' started. Log: $log_file"
    done
}


# start_orientation() {
#     echo "Starting Orientation Classification Service on port 9091..."
#     /home/hoangnv/anaconda3/envs/ocr/bin/uvicorn app.orientation_classify:app \
#         --host 0.0.0.0 \
#         --port 9091 \
#         > ./logs/orientation_service.log 2>&1 &
# }






# --- Main Execution ---
echo "========================================"
echo "  Starting OCR Pipeline Services (Dynamic Routing)"
echo "========================================"
echo "This script assumes RabbitMQ & PostgreSQL are running."

# 1. Start Detectron2 Microservice (MUST start first - workers depend on it)
start_detectron2_service
sleep 3

# 2. Start API Server
start_fastapi_server
sleep 5

# 3. Start Celery Workers for the 3-Stage Pipeline
echo "--- Starting Celery Worker Groups ---"
echo "Note: All workers will call Detectron2 service (shared model, single vRAM usage)"

# Stage 1: Preparation & Routing (Lightweight, CPU/IO-bound)
start_celery_workers "prepare_queue" "$DEFAULT_PREPARE_WORKERS" "$CPU_CONCURRENCY"

# Stage 2: Processing (Heavyweight, GPU-bound) - This one queue handles all flows.
start_celery_workers "process_queue" "$DEFAULT_PROCESS_WORKERS" "$GPU_CONCURRENCY"

# Stage 3: Webhook (Lightweight, Network-bound)
start_celery_workers "webhook_queue" "$DEFAULT_WEBHOOK_WORKERS" "$CPU_CONCURRENCY"

# Stage 4: Database Operations (Lightweight, I/O-bound)
start_celery_workers "db_queue" "$DEFAULT_DB_WORKERS" "$CPU_CONCURRENCY"

# Stage 5: Verify Queue (Lightweight, CPU-bound)
start_celery_workers "verify_queue" "$DEFAULT_VERIFY_WORKERS" "$GPU_CONCURRENCY"

# start_orientation


# 4. Start Flower for Monitoring
echo "Starting Flower for monitoring on port 5555..."
export FLOWER_UNAUTHENTICATED_API=true
nohup /home/hoangnv/anaconda3/envs/ocr/bin/celery -A app.celery_app flower --port=5555 > /dev/null 2>&1 &



echo ""
echo "All application services have been started."
echo "--------------------------------"
echo "To monitor workers:"
echo "  celery -A app.celery_app inspect active"
echo "To see stats:"
echo "  celery -A app.celery_app status"
echo "To start Flower for web monitoring:"
echo "  celery -A app.celery_app flower --port=5555"
echo ""
echo "To stop the application services, run:"
echo "  pkill -f 'celery -A app.celery_app worker' && pkill -f 'uvicorn app.main_celery:app'"
echo "--------------------------------"
