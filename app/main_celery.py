import asyncio
import uuid
import shutil
import logging
import datetime
import os
import requests
import httpx
import json
import base64

from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl, Field
from typing import Dict, Any, Optional
from PIL import Image
from io import BytesIO
from pdf2image import convert_from_bytes
from dotenv import load_dotenv
from celery.result import AsyncResult
from celery import chain

from .celery_app import celery_app
from .config import rabbitmq_url
from .utils import detect_and_warp
from .vision_service import (
    call_vllm_async,
    call_llm_for_profile_name,
    call_llm_for_id_info,
    call_llm_for_hoso_info
)
from .tasks import (
    routing_and_preparation_task,
    dispatch_and_process_task,
    send_webhook_task,
    ocr_process_task,
    save_results_to_db_task,
    verify_queue_task,
    resend_webhook_task
)
from .models import (
    OCRRequest, SubmitResponse, StatusResponse, ImageProcessingRequest,
    ProfileRequest, ProfileResponse, IdRequest, IdResponse,
    QueueStatusResponse, QueueControlResponse, WorkerInfo,
    WorkerStartRequest, WorkerStopRequest, WorkerRestartRequest,
    WorkerStartResponse, WorkerStopResponse, WorkerRestartResponse,
    WorkerStatusResponse, WorkerPresetsResponse, WorkerPreset
)
from .worker_manager import (
    start_workers, stop_workers, restart_workers,
    get_worker_status, get_presets, pause_queue,
    resume_queue, get_pause_status, force_pause_queue
)
from .flows import government_flow, hoso_flow   # ← Sửa thành dòng này

load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Dynamic OCR Webhook Service (Celery)",
    description="Asynchronous OCR processing API with dynamic workflow routing",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ====================== ENDPOINTS ======================

@app.post("/api/create_profile_name", response_model=ProfileResponse, status_code=200)
async def create_profile_name(request: ProfileRequest):
    logger.info(f"Received profile creation request for customer_id: {request.customer_id}")
    profile_name = call_llm_for_profile_name(request.info)
    logger.info(f"Profile name is {profile_name}")
    return ProfileResponse(
        customer_id=request.customer_id,
        config_template_id=request.config_template_id,
        profile_name=profile_name
    )


@app.post("/api/id_card_extraction", response_model=IdResponse, status_code=200)
async def id_info_extract(request: IdRequest):
    id_info = call_llm_for_id_info(
        front_id_base64=request.front_id_base64,
        back_id_base64=request.back_id_base64
    )
    logger.info(f"ID info extracted successfully")
    return IdResponse(**id_info)


@app.post("/api/hoso_viettay", status_code=200)
async def hoso_info_extract(upload_file: UploadFile = File(...)):
    """
    Xử lý hồ sơ viết tay - Phiên bản đã tối ưu và debug tốt
    """
    request_id = str(uuid.uuid4())
    temp_folder = f"./temp_processing/hoso_{request_id}"

    try:
        if upload_file.content_type != "application/pdf":
            raise HTTPException(status_code=400, detail="File phải là PDF")

        await upload_file.seek(0)  # Đảm bảo đọc từ đầu
        pdf_bytes = await upload_file.read()

        logger.info(
            f"[HOSO_VIETTAY] Nhận file thành công | Request ID: {request_id} | Kích thước: {len(pdf_bytes) / 1024:.1f} KB")

        os.makedirs(f"{temp_folder}/pages", exist_ok=True)

        # Convert PDF sang ảnh (tối ưu cho chữ viết tay)
        images = convert_from_bytes(
            pdf_bytes,
            dpi=300,  # Tăng chất lượng cho viết tay
            fmt='jpeg',
            thread_count=4
        )

        image_paths = []
        for i, img in enumerate(images):
            img_path = f"{temp_folder}/pages/page_{i + 1:02d}.jpg"

            # Resize nếu ảnh quá lớn
            if img.width > 2200:
                ratio = 2200 / img.width
                img = img.resize((2200, int(img.height * ratio)), Image.LANCZOS)

            img.save(img_path, "JPEG", quality=92)
            image_paths.append(img_path)

        context = {
            "image_paths": image_paths,
            "temp_folder": temp_folder,
            "customer_id": 1,
            "config_template_id": 1,
            "request_id": request_id,
            "s3_path": f"local_hoso_{request_id}.pdf",
            "callback_url": "",
            "creator": "system",
            "created_at": datetime.datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
            "document_id": None,
            "flow_type": "hoso",  # ← Quan trọng
            "pages_number": len(image_paths)
        }

        logger.info(f"[HOSO_VIETTAY] Đã convert {len(image_paths)} trang, bắt đầu xử lý flow...")

        # === SỬA Ở ĐÂY: Dùng hoso_flow thay vì government_flow ===
        result = hoso_flow(context, logger)  # ← Dùng hoso_flow

        # Dọn dẹp
        shutil.rmtree(temp_folder, ignore_errors=True)

        final_json = result.get("final_json", result)

        logger.info(f"[HOSO_VIETTAY] Hoàn thành thành công | Request: {request_id}")

        return {
            "error_code": 200,
            "error_message": "Xử lý hồ sơ viết tay thành công",
            "request_id": request_id,
            "data": final_json
        }

    except Exception as e:
        logger.error(f"[HOSO_VIETTAY] LỖI: {str(e)}", exc_info=True)
        shutil.rmtree(temp_folder, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý hồ sơ: {str(e)}")

@app.post("/api/submit-ocr", response_model=SubmitResponse, status_code=202)
async def submit_ocr_request(request: OCRRequest):
    logger.info(f"Received OCR request for S3 path: {request.s3_path}, Template ID: {request.config_template_id}")

    workflow = chain(
        routing_and_preparation_task.s(
            s3_path=request.s3_path,
            customer_id=request.customer_id,
            config_template_id=request.config_template_id,
            access_key=request.access_key,
            secret_key=request.secret_key,
            endpoint=request.endpoint,
            callback_url=str(request.callback_url),
            document_id=request.document_id
        ).set(queue='prepare_queue'),

        dispatch_and_process_task.s().set(queue='process_queue'),
        send_webhook_task.s().set(queue='webhook_queue'),
        save_results_to_db_task.s().set(queue='db_queue'),
        verify_queue_task.s().set(queue='verify_queue'),
        resend_webhook_task.s().set(queue='webhook_queue')
    )

    task_chain = workflow.apply_async()

    return SubmitResponse(
        error_code=202,
        error_message="Đã nhận yêu cầu xử lý OCR. Kết quả sẽ được gửi đến callback URL khi hoàn thành.",
        request_id=task_chain.id
    )


@app.post("/api/crop-ocr")
async def crop_ocr_request(image: ImageProcessingRequest):
    try:
        result = ocr_process_task(image_base64=image.image)
        return {"result": result.strip() if result else ""}
    except Exception as e:
        logger.error(f"Error in crop-ocr: {e}")
        return {"result": ""}


@app.get("/api/request-status/{request_id}", response_model=StatusResponse)
async def get_request_status(request_id: str):
    task_result = AsyncResult(request_id, app=celery_app)
    result_info = str(task_result.info) if isinstance(task_result.info, Exception) else task_result.info

    return StatusResponse(
        request_id=request_id,
        status=task_result.state,
        result=result_info
    )


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.datetime.now().isoformat()}


# ====================== Queue & Worker Management APIs ======================
# (Giữ nguyên phần này vì bạn đã viết khá ổn)

# ... (toàn bộ phần Queue Management và Worker Management giữ nguyên như code bạn gửi) ...

# Bạn có thể dán tiếp phần Queue và Worker từ code cũ vào đây

# ==============================================================================
# Queue Management APIs
# ==============================================================================

@app.get("/api/queue/process-queue/status", response_model=QueueStatusResponse)
async def get_process_queue_status():
    """
    API 1: Get status of process_queue including active workers and pending tasks.

    Returns:
    - queue_name: Name of the queue
    - total_workers: Total number of workers handling this queue
    - active_workers: Number of workers currently processing tasks
    - total_active_tasks: Number of tasks currently being executed
    - total_reserved_tasks: Number of tasks waiting in worker's queue
    - messages_in_queue: Number of messages in RabbitMQ queue
    - workers_detail: List of workers with their task counts
    - status: Overall queue status (idle/busy/paused)
    """
    try:
        from celery import current_app
        inspect = current_app.control.inspect()

        # Get active and reserved tasks
        active_tasks = inspect.active() or {}
        reserved_tasks = inspect.reserved() or {}

        # Collect information about workers handling process_queue
        workers_detail = []
        total_active = 0
        total_reserved = 0
        active_worker_count = 0

        # Get all workers
        all_workers = set(list(active_tasks.keys()) + list(reserved_tasks.keys()))

        for worker in all_workers:
            # Check if this worker handles process_queue
            if 'process_queue' not in worker:
                continue

            active_count = 0
            reserved_count = 0

            # Count active tasks
            if worker in active_tasks:
                for task in active_tasks[worker]:
                    if 'process_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                        active_count += 1

            # Count reserved tasks
            if worker in reserved_tasks:
                for task in reserved_tasks[worker]:
                    if 'process_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                        reserved_count += 1

            total_active += active_count
            total_reserved += reserved_count

            if active_count > 0:
                active_worker_count += 1

            workers_detail.append(WorkerInfo(
                worker_name=worker,
                active_tasks=active_count,
                reserved_tasks=reserved_count
            ))

        # Try to get RabbitMQ queue length (optional, may fail if management API not enabled)
        messages_in_queue = 0
        try:
            from requests.auth import HTTPBasicAuth
            response = requests.get(rabbitmq_url, auth=HTTPBasicAuth("guest", "guest"), timeout=2)
            if response.status_code == 200:
                queue_info = response.json()
                messages_in_queue = queue_info.get("messages_ready", 0)
        except Exception as e:
            logger.warning(f"Could not get RabbitMQ queue length: {e}")

        # Determine status
        if total_active > 0 or total_reserved > 0 or messages_in_queue > 0:
            status = "busy"
        else:
            status = "idle"

        return QueueStatusResponse(
            queue_name="process_queue",
            total_workers=len(workers_detail),
            active_workers=active_worker_count,
            total_active_tasks=total_active,
            total_reserved_tasks=total_reserved,
            messages_in_queue=messages_in_queue,
            workers_detail=workers_detail,
            status=status
        )

    except Exception as e:
        logger.error(f"Error getting process_queue status: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error getting queue status: {str(e)}")


@app.get("/api/queue/verify-queue/status", response_model=QueueStatusResponse)
async def get_verify_queue_status():
    """
    API 2: Get status of verify_queue including active workers and pending tasks.

    Returns same structure as process_queue status endpoint.
    """
    try:
        from celery import current_app
        inspect = current_app.control.inspect()

        # Get active and reserved tasks
        active_tasks = inspect.active() or {}
        reserved_tasks = inspect.reserved() or {}

        # Collect information about workers handling verify_queue
        workers_detail = []
        total_active = 0
        total_reserved = 0
        active_worker_count = 0

        # Get all workers
        all_workers = set(list(active_tasks.keys()) + list(reserved_tasks.keys()))

        for worker in all_workers:
            # Check if this worker handles verify_queue
            if 'verify_queue' not in worker:
                continue

            active_count = 0
            reserved_count = 0

            # Count active tasks
            if worker in active_tasks:
                for task in active_tasks[worker]:
                    if 'verify_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                        active_count += 1

            # Count reserved tasks
            if worker in reserved_tasks:
                for task in reserved_tasks[worker]:
                    if 'verify_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                        reserved_count += 1

            total_active += active_count
            total_reserved += reserved_count

            if active_count > 0:
                active_worker_count += 1

            workers_detail.append(WorkerInfo(
                worker_name=worker,
                active_tasks=active_count,
                reserved_tasks=reserved_count
            ))

        # Try to get RabbitMQ queue length
        messages_in_queue = 0
        try:
            from requests.auth import HTTPBasicAuth
            response = requests.get(rabbitmq_url, auth=HTTPBasicAuth("guest", "guest"), timeout=2)
            if response.status_code == 200:
                queue_info = response.json()
                messages_in_queue = queue_info.get("messages_ready", 0)
        except Exception as e:
            logger.warning(f"Could not get RabbitMQ queue length: {e}")

        # Determine status
        if total_active > 0 or total_reserved > 0:
        # or messages_in_queue > 0:
            status = "busy"
        else:
            status = "idle"

        return QueueStatusResponse(
            queue_name="verify_queue",
            total_workers=len(workers_detail),
            active_workers=active_worker_count,
            total_active_tasks=total_active,
            total_reserved_tasks=total_reserved,
            messages_in_queue=messages_in_queue,
            workers_detail=workers_detail,
            status=status
        )

    except Exception as e:
        logger.error(f"Error getting verify_queue status: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error getting queue status: {str(e)}")


@app.post("/api/queue/verify-queue/pause", response_model=QueueControlResponse)
async def pause_verify_queue(force: bool = False):
    """
    Pause verify_queue via Flower cancel-consumer API.
    - force=false (default): Workers stop consuming nhưng chạy hết task đã prefetch.
    - force=true: Revoke reserved tasks (trả về RabbitMQ) + terminate active tasks (dừng ngay).
    """
    try:
        if force:
            logger.info("FORCE pausing verify_queue: revoke reserved + terminate active...")
            result = force_pause_queue("verify_queue", terminate_active=True)
            status = "success" if result["status"] == "force_paused" else "error"
            msg = result["message"]
        else:
            logger.info("Pausing verify_queue via Flower...")
            result = pause_queue("verify_queue")
            status = "success" if result["status"] in ("paused", "already_paused") else "error"
            msg = result["message"]

        return QueueControlResponse(
            queue_name="verify_queue",
            action="paused",
            status=status,
            message=msg
        )
    except Exception as e:
        logger.error(f"Error pausing verify_queue: {e}", exc_info=True)
        return QueueControlResponse(
            queue_name="verify_queue",
            action="paused",
            status="error",
            message=f"Error: {str(e)}"
        )


@app.post("/api/queue/verify-queue/resume", response_model=QueueControlResponse)
async def resume_verify_queue():
    """Resume verify_queue via Flower add-consumer API."""
    try:
        logger.info("Resuming verify_queue via Flower...")
        result = resume_queue("verify_queue")

        status = "success" if result["status"] in ("resumed", "already_running") else "error"

        return QueueControlResponse(
            queue_name="verify_queue",
            action="resumed",
            status=status,
            message=result["message"]
        )
    except Exception as e:
        logger.error(f"Error resuming verify_queue: {e}", exc_info=True)
        return QueueControlResponse(
            queue_name="verify_queue",
            action="resumed",
            status="error",
            message=f"Error: {str(e)}"
        )


@app.get("/api/queue/verify-queue/pause-status")
async def get_verify_queue_pause_status():
    """Check verify_queue pause status via Flower. Returns consumers, queue length, pause state."""
    try:
        result = get_pause_status("verify_queue")
        return result
    except Exception as e:
        logger.error(f"Error getting pause status: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


# ==============================================================================
# Worker Management APIs
# ==============================================================================

@app.post("/api/workers/start", response_model=WorkerStartResponse)
async def api_start_workers(request: WorkerStartRequest):
    """Start Celery workers for a queue."""
    try:
        logger.info(f"Starting {request.num_workers} worker(s) for {request.queue_name} (concurrency={request.concurrency})")
        result = start_workers(
            queue_name=request.queue_name,
            num_workers=request.num_workers,
            concurrency=request.concurrency
        )
        return WorkerStartResponse(**result)
    except Exception as e:
        logger.error(f"Error starting workers: {e}", exc_info=True)
        return WorkerStartResponse(
            status="error",
            message=f"Failed to start workers: {str(e)}",
            pids=[]
        )


@app.post("/api/workers/stop", response_model=WorkerStopResponse)
async def api_stop_workers(request: WorkerStopRequest):
    """Stop all workers for a queue via Flower shutdown API."""
    try:
        logger.info(f"Stopping all workers for {request.queue_name}")
        result = stop_workers(queue_name=request.queue_name)
        return WorkerStopResponse(**result)
    except Exception as e:
        logger.error(f"Error stopping workers: {e}", exc_info=True)
        return WorkerStopResponse(
            status="error",
            message=f"Failed to stop workers: {str(e)}",
            stopped=[]
        )


@app.post("/api/workers/restart", response_model=WorkerRestartResponse)
async def api_restart_workers(request: WorkerRestartRequest):
    """Restart workers: shutdown via Flower then start new ones."""
    try:
        logger.info(f"Restarting workers for {request.queue_name}")
        result = restart_workers(
            queue_name=request.queue_name,
            num_workers=request.num_workers,
            concurrency=request.concurrency
        )
        return WorkerRestartResponse(**result)
    except Exception as e:
        logger.error(f"Error restarting workers: {e}", exc_info=True)
        return WorkerRestartResponse(
            status="error",
            message=f"Failed to restart workers: {str(e)}",
            stop_result={},
            start_result={}
        )


@app.get("/api/workers/status", response_model=WorkerStatusResponse)
async def api_worker_status(queue_name: str = None):
    """Get worker status from Flower API (real-time, reliable)."""
    try:
        logger.info(f"Getting worker status (filter: {queue_name})")
        result = get_worker_status(queue_name=queue_name)
        return WorkerStatusResponse(**result)
    except Exception as e:
        logger.error(f"Error getting worker status: {e}", exc_info=True)
        return WorkerStatusResponse(
            total_workers=0,
            workers=[],
            filter=queue_name
        )


@app.get("/api/workers/presets", response_model=WorkerPresetsResponse)
async def api_worker_presets():
    """Get available worker configuration presets."""
    try:
        presets_dict = get_presets()
        # Convert to Pydantic models
        presets = {
            name: WorkerPreset(**config)
            for name, config in presets_dict.items()
        }
        return WorkerPresetsResponse(presets=presets)
    except Exception as e:
        logger.error(f"Error getting presets: {e}", exc_info=True)
        return WorkerPresetsResponse(presets={})


@app.post("/api/workers/start-preset")
async def api_start_preset(request: WorkerStopRequest):
    """Start workers using preset configuration."""
    try:
        presets = get_presets()

        if request.queue_name not in presets:
            raise HTTPException(
                status_code=400,
                detail=f"No preset found for queue '{request.queue_name}'. Available: {list(presets.keys())}"
            )

        preset = presets[request.queue_name]
        logger.info(f"Starting workers for {request.queue_name} with preset: {preset}")

        result = start_workers(
            queue_name=request.queue_name,
            num_workers=preset["num_workers"],
            concurrency=preset["concurrency"]
        )

        return WorkerStartResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting preset workers: {e}", exc_info=True)
        return WorkerStartResponse(
            status="error",
            message=f"Failed to start workers: {str(e)}",
            pids=[]
        )
