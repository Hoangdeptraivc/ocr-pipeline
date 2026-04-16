import logging
import os
import shutil
import torch
import gc
from celery import chain
from celery.utils.log import get_task_logger
import requests
from .celery_app import celery_app
from botocore.exceptions import ClientError
from .utils import download_from_s3, convertPDFImage, send_webhook_sync, get_template_name, get_pdf_metadata, deskew, process_text, variants, insert_newline_after_title
# from .orientation_classify import image_orientation_classification
from .models import OCRWebhookResponse, OCRMetaResponse, OCRDataResponse
from .flows import government_flow, curriculum_vitae_flow, chinhly_flow, _ocr_cropped_image_processing, hoso_flow
import cv2
from dotenv import load_dotenv
import psycopg2
import json
from datetime import datetime
import time
load_dotenv()


celery_logger = get_task_logger(__name__)


# ==============================================================================
#  TASK 1: Routing and Preparation
# ==============================================================================
@celery_app.task(name="routing_and_preparation_task", bind=True, max_retries=0)
def routing_and_preparation_task(self, s3_path: str, customer_id: int, config_template_id: int, access_key: str, secret_key: str, endpoint: str, callback_url: str, document_id: int):
    """
    Downloads file, converts to images, determines the processing flow,
    and passes context to the next task.
    """
    celery_logger.info(f"Routing & Prep Task ({self.request.id}): Starting for {s3_path}")
    temp_folder = f'./temp_processing/{self.request.id}'

    try:
        file_path, content_type = download_from_s3(s3_path, temp_folder, access_key, secret_key, endpoint)
        if content_type != 'application/pdf':
            raise ValueError(f"Unsupported file type: {content_type}")       
        else:
            page_image_folder = os.path.join(temp_folder, "pages")
            image_paths = convertPDFImage(file_path, page_image_folder)
            if image_paths is None or len(image_paths) == 0:
                raise ValueError("PDF conversion resulted in no images.")  
            else:
                img_input = cv2.imread(image_paths[0])
                result = deskew(img_input)
                cv2.imwrite(image_paths[0], result)       
          
            # try:             
            #     url = 'http://localhost:9091/classify_orientation/'
            #     response = requests.post(url, params={"image_path": image_paths[0]})
            #     celery_logger.info(f"Orientation classification response: {response.json()}")
            #     # orientation = image_orientation_classification(image_paths[0])
            #     # celery_logger.info(f"Image orientation: {orientation}")
            # except Exception as e:
            #     celery_logger.error(f"Orientation classification failed: {e}", exc_info=True)

            template_name = get_template_name(customer_id, config_template_id, celery_logger)
            creator = get_pdf_metadata(file_path).get('/Creator', 'Unknown')
            created_at_raw = get_pdf_metadata(file_path).get('/CreationDate', '').replace("D:", "").replace("'", "")
            created_at_raw = created_at_raw[:14] if len(created_at_raw) >= 14 else ''

            from datetime import datetime
            # If PDF has valid CreationDate metadata, use it; otherwise use current time
            if created_at_raw and len(created_at_raw) == 14:
                try:
                    created_at = datetime.strptime(created_at_raw, "%Y%m%d%H%M%S")
                except ValueError:
                    celery_logger.warning(f"Routing & Prep Task ({self.request.id}): Invalid CreationDate format '{created_at_raw}', using current time")
                    created_at = datetime.now()
            else:
                celery_logger.info(f"Routing & Prep Task ({self.request.id}): No CreationDate metadata found, using current time")
                created_at = datetime.now()

            formatted_created_at = created_at.strftime("%H:%M:%S %d/%m/%Y")
            flow_type = 'government' # Default flow
            
            # Check for more specific keywords first
            if 'chỉnh lý' in template_name.lower():
                flow_type = 'chinhly'
            elif 'chính quyền' in template_name.lower():
                flow_type = 'government'
            elif 'lý lịch' in template_name.lower():
                flow_type = 'cv'
            elif 'hồ sơ' in template_name.lower():
                flow_type = 'hoso'
            
            celery_logger.info(f"Routing & Prep Task ({self.request.id}): Determined flow_type='{flow_type}'")
            celery_logger.info(f"Creator metadata extracted: {creator}")
            celery_logger.info(f"Created_at metadata extracted: {get_pdf_metadata(file_path).get('/CreationDate', '')}")

        return {
            "flow_type": flow_type,
            "image_paths": image_paths,
            "temp_folder": temp_folder,
            "s3_path": s3_path,
            "customer_id": customer_id,
            "config_template_id": config_template_id,
            "request_id": self.request.id,
            "creator": creator,
            "created_at": formatted_created_at,
            "callback_url": callback_url,  # Add callback_url to context
            "document_id": document_id  # Add document_id to context
        }
    # MODIFIED: Added specific handling for S3 ClientError
    except ClientError as e:
        # MODIFIED: The correct error code for a missing S3 key is 'NoSuchKey'
        if e.response['Error']['Code'] == 'NoSuchKey':
            # This is a permanent "File Not Found" error. Do not retry.
            celery_logger.error(f"Routing & Prep Task ({self.request.id}) failed: File not found on S3 at {s3_path}.")
            error_response = OCRWebhookResponse(
                meta=OCRMetaResponse(error_code=404, error_message=f"File not found on S3: {s3_path}"),
                data=OCRDataResponse(path=s3_path, raw_text="", type_document=config_template_id, creator="", created_at="", json={}, document_id=document_id),
                request_id=self.request.id
            ).dict()
            celery_logger.info(f"the current response is {error_response}")
            send_webhook_sync(callback_url, error_response)
            # After sending the webhook, we do not raise an exception, allowing the task to end gracefully.
        else:
            # Another S3-related error occurred (e.g., credentials, permissions). Treat as 500 and retry.
            celery_logger.error(f"Routing & Prep Task ({self.request.id}) failed with S3 error: {e}", exc_info=True)
            if self.request.retries >= self.max_retries:
                error_response = OCRWebhookResponse(
                    meta=OCRMetaResponse(error_code=500, error_message=f"Processing failed due to S3 error: {str(e)}"),
                    data=OCRDataResponse(path=s3_path, raw_text="", type_document=config_template_id, creator="", created_at="", json={}, document_id=document_id),
                    request_id=self.request.id
                ).dict()
                send_webhook_sync(callback_url, error_response)
            raise self.retry(exc=e, countdown=10)

    except Exception as e:
        # Handles all other errors (e.g., PDF conversion, network issues)
        celery_logger.error(f"Routing & Prep Task ({self.request.id}) failed: {e}", exc_info=True)
        if self.request.retries >= self.max_retries:
            celery_logger.error(f"Task {self.request.id} failed permanently. Sending error webhook.")
            error_response = OCRWebhookResponse(
                meta=OCRMetaResponse(error_code=500, error_message=f"Processing failed in preparation stage: {str(e)}"),
                data=OCRDataResponse(path=s3_path, raw_text="", type_document=config_template_id, creator="", created_at="", json={}, document_id=document_id),
                request_id=self.request.id
            ).dict()
            send_webhook_sync(callback_url, error_response)
        raise self.retry(exc=e, countdown=10)
        
    finally:
        # Cleanup is now in a finally block to ensure it runs even after a 404
        if 'temp_folder' in locals() and os.path.exists(temp_folder):
            pass
            # shutil.rmtree(temp_folder)


# ==============================================================================
#  TASK 2: Dispatcher (The new central processing task)
# ==============================================================================
@celery_app.task(name="dispatch_and_process_task", bind=True, max_retries=0)
def dispatch_and_process_task(self, context: dict):
    """
    Receives context from the prep task and dispatches to the correct flow logic.
    """
    flow_type = context.get("flow_type")
    # author = context.get("author", "Unknown")
    celery_logger.info(f"Dispatcher Task ({self.request.id}): Received context for flow: {flow_type}")

    try:
        # --- UPDATED DISPATCHING LOGIC ---
        if flow_type == 'chinhly':
            result = chinhly_flow(context, celery_logger)
        elif flow_type == 'government':
            result = government_flow(context, celery_logger)
        elif flow_type == 'cv':
            result = curriculum_vitae_flow(context, celery_logger)
        elif flow_type == 'hoso':
            result = hoso_flow(context, celery_logger)
        
        context.update(result)
        celery_logger.info(f"The current result is {result}")
        return context

    except Exception as e:
        celery_logger.error(f"Dispatcher Task ({self.request.id}) failed during flow '{flow_type}': {e}", exc_info=True)
        
        # MODIFIED: Send error webhook if all retries are exhausted
        callback_url = context.get("callback_url")
        if self.request.retries >= self.max_retries:
            celery_logger.error(f"Task {self.request.id} failed permanently. Sending error webhook.")
            if callback_url:
                error_response = OCRWebhookResponse(
                    meta=OCRMetaResponse(error_code=500, error_message=f"Lỗi xử lý ở luồng '{flow_type}': {str(e)}"),
                    data=OCRDataResponse(
                        path=context.get("s3_path", "Unknown"),
                        raw_text="",
                        type_document=context.get("config_template_id", 0),
                        creator=context.get("creator", ""),
                        created_at=context.get("created_at", ""),
                        json={},
                        document_id=context.get("document_id")
                    ),
                    request_id=context.get("request_id")
                ).dict()
                send_webhook_sync(callback_url, error_response)
                celery_logger.info(f"webhook error successfully submitted")

        raise self.retry(exc=e, countdown=15)



# ==============================================================================
#  TASK 3: Final Webhook and Cleanup Task (Largely Unchanged)
# ==============================================================================
@celery_app.task(bind=True, name="send_webhook_task", max_retries=0)
def send_webhook_task(self, context: dict):
    """Receives final data, sends the webhook, and performs cleanup."""
    request_id = self.request.id
    temp_folder = context.get("temp_folder")
    callback_url = context.get("callback_url", "")
    flow_type = context.get("flow_type", "unknown")

    try:
        celery_logger.info(f"Webhook Task ({request_id}): Preparing to send result.")
        celery_logger.info(f"Webhook Task ({request_id}): Callback URL: {callback_url}")

        webhook_data = OCRWebhookResponse(
            meta=OCRMetaResponse(error_code=200, error_message="Xử lý OCR thành công!"),
            data=OCRDataResponse(
                path=context["s3_path"],
                raw_text=context.get("raw_text", ""),
                type_document=context["config_template_id"],
                creator=context.get("creator", "Unknown"),
                created_at=context.get("created_at", ""),
                json=context.get("final_json", {}),
                verified=False,  # Added: initial OCR results, not yet verified
                document_id=context.get("document_id")
            ),
            request_id=request_id
        ).dict()
        celery_logger.info(f"Webhook json sent: {webhook_data}")
        send_webhook_sync(callback_url, webhook_data)

        # Return the full context so the next task can access the OCR results
        return context
        
    except Exception as e:
        celery_logger.error(f"Webhook Task ({request_id}) failed: {e}", exc_info=True)
        raise self.retry(exc=e, countdown=20)
        
    # finally:
    #     if flow_type != "chinhly":
    #         if temp_folder and os.path.exists(temp_folder):
    #             try:
    #                 # shutil.rmtree(temp_folder)
    #                 celery_logger.info(f"Webhook Task ({request_id}): Cleaned up temp folder {temp_folder}.")
    #             except Exception as cleanup_error:
    #                 celery_logger.error(f"Webhook Task ({request_id}): Cleanup failed for {temp_folder}: {cleanup_error}")
    #         if torch.cuda.is_available():
    #             torch.cuda.empty_cache()
    #         gc.collect()
    #     else:
    #         pass

# ==============================================================================
#  TASK 4: OCR Task 
# ==============================================================================

@celery_app.task(name="ocr_process_task", bind=True, max_retries=0)
def ocr_process_task(self, image_base64: str):
    """
    Receives context from the prep task and dispatches to the correct flow logic.
    """
    try:
        ocr_result = _ocr_cropped_image_processing(image_base64, celery_logger)
        return ocr_result
    except Exception as e:
        celery_logger.error(f"OCR Task error: {e}", exc_info=True)
        raise self.retry(exc=e, countdown=15)


# ==============================================================================
#  TASK 5: Save Results to Database
# ==============================================================================
@celery_app.task(bind=True, name="save_results_to_db_task", max_retries=3)
def save_results_to_db_task(self, context: dict):
    """
    Saves OCR processing results to PostgreSQL database after webhook is sent.
    """
    request_id = context.get("request_id", self.request.id)
    callback_url = context.get("callback_url", "")

    try:
        celery_logger.info(f"Save DB Task ({request_id}): Saving OCR results to local database.")
        celery_logger.info(f"Context keys available: {list(context.keys())}")
        celery_logger.info(f"Context data - s3_path: {context.get('s3_path')}, customer_id: {context.get('customer_id')}, config_template_id: {context.get('config_template_id')}, callback_url: {callback_url}")

        # Connect to local PostgreSQL database (same as Celery result backend)
        conn = psycopg2.connect(
            host="localhost",
            port=5432,
            database="celery_results",
            user="celery_user",
            password="tryAndTouchThisBitch"
        )
        cursor = conn.cursor()

        # Create table if not exists
        create_table_query = """
        CREATE TABLE IF NOT EXISTS ocr_results (
            id SERIAL PRIMARY KEY,
            request_id VARCHAR(255) UNIQUE NOT NULL,
            s3_path TEXT,
            customer_id INTEGER,
            config_template_id INTEGER,
            callback_url TEXT,
            raw_text TEXT,
            final_json JSONB,
            verified_json JSONB,
            creator VARCHAR(255),
            created_at VARCHAR(255),
            flow_type VARCHAR(50),
            image_paths TEXT[],
            processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            verified_at TIMESTAMP,
            status VARCHAR(50) DEFAULT 'completed',
            document_id INTEGER
        );
        """
        cursor.execute(create_table_query)

        # Add new columns if they don't exist (for existing tables)
        alter_table_queries = [
            "ALTER TABLE ocr_results ADD COLUMN IF NOT EXISTS verified_json JSONB;",
            "ALTER TABLE ocr_results ADD COLUMN IF NOT EXISTS verified_at TIMESTAMP;",
            "ALTER TABLE ocr_results ADD COLUMN IF NOT EXISTS image_paths TEXT[];"
        ]

        for alter_query in alter_table_queries:
            try:
                cursor.execute(alter_query)
                celery_logger.info(f"Executed: {alter_query}")
            except Exception as e:
                celery_logger.warning(f"Could not execute {alter_query}: {e}")

        # Insert OCR results
        insert_query = """
        INSERT INTO ocr_results
        (request_id, s3_path, customer_id, config_template_id, callback_url,
         raw_text, final_json, creator, created_at, flow_type, image_paths, status, document_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (request_id)
        DO UPDATE SET
            raw_text = EXCLUDED.raw_text,
            final_json = EXCLUDED.final_json,
            image_paths = EXCLUDED.image_paths,
            processed_at = CURRENT_TIMESTAMP,
            status = EXCLUDED.status,
            document_id = EXCLUDED.document_id;
        """

        cursor.execute(insert_query, (
            request_id,
            context.get("s3_path"),
            context.get("customer_id"),
            context.get("config_template_id"),
            callback_url,
            context.get("raw_text", ""),
            json.dumps(context.get("final_json", {})),
            context.get("creator", "Unknown"),
            context.get("created_at", ""),
            context.get("flow_type", "unknown"),
            context.get("image_paths", []),
            "completed",
            context.get("document_id")
        ))

        conn.commit()
        cursor.close()
        conn.close()

        celery_logger.info(f"Save DB Task ({request_id}): Successfully saved results to database.")

        # Return the full context so the next task can access the OCR results
        return context

    except Exception as e:
        celery_logger.error(f"Save DB Task ({request_id}) failed: {e}", exc_info=True)
        if self.request.retries < self.max_retries:
            raise self.retry(exc=e, countdown=30)
        else:
            celery_logger.error(f"Save DB Task ({request_id}): Failed permanently after {self.max_retries} retries.")
            # Still return context so the chain can continue
            return context


# ==============================================================================
#  TASK 6: Verify Queue Task (Verifies OCR results using qwen3-vl:8b-thinking)
# ==============================================================================
@celery_app.task(bind=True, name="verify_queue_task", max_retries=5)
def verify_queue_task(self, context: dict):
    """
    Verifies OCR results using qwen3-vl:8b-thinking model.
    Reloads OCR results from DB, sends to LLM for verification, and updates with verified results.

    AND Logic:
    1. Wait for process_queue to be 100% empty (no active/reserved tasks)
    2. THEN wait additional 10 minutes after process_queue becomes idle
    3. THEN start verification


    """
    request_id = context.get("request_id", self.request.id)
    temp_folder = context.get("temp_folder")
    flow_type = context.get("flow_type", "unknown")

    if flow_type == "chinhly":
        try:
            import time

            # Check if there are any active/reserved tasks in process_queue
            from celery import current_app
            inspect = current_app.control.inspect()

            # Get active tasks (currently executing)
            active_tasks = inspect.active()
            # Get reserved tasks (waiting to be executed by workers)
            reserved_tasks = inspect.reserved()

            process_queue_busy = False
            total_process_tasks = 0

            if active_tasks:
                for worker, tasks in active_tasks.items():
                    for task in tasks:
                        if 'process_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                            total_process_tasks += 1
                            process_queue_busy = True

            if reserved_tasks:
                for worker, tasks in reserved_tasks.items():
                    for task in tasks:
                        if 'process_queue' in task.get('delivery_info', {}).get('routing_key', ''):
                            total_process_tasks += 1
                            process_queue_busy = True

            # AND Logic: Step 1 - Wait for process_queue to be empty
            if process_queue_busy:
                # process_queue still has tasks - reset idle timestamp and retry
                if "process_queue_idle_since" in context:
                    del context["process_queue_idle_since"]  # Reset if it was idle before

                celery_logger.info(f"Verify Queue Task ({request_id}): process_queue has {total_process_tasks} tasks running/reserved. Waiting for process_queue to be empty... (Attempt {self.request.retries + 1}/{self.max_retries + 1})")
                raise self.retry(countdown=60)

            # AND Logic: Step 2 - process_queue is empty, now wait additional 10 minutes
            process_queue_idle_since = context.get("process_queue_idle_since")

            if not process_queue_idle_since:
                # process_queue just became idle - record timestamp
                process_queue_idle_since = time.time()
                context["process_queue_idle_since"] = process_queue_idle_since
                celery_logger.info(f"Verify Queue Task ({request_id}): process_queue is now empty. Starting 10-minute wait period before verification... (Attempt {self.request.retries + 1}/{self.max_retries + 1})")
                raise self.retry(countdown=60)

            # Calculate how long process_queue has been idle
            idle_duration = time.time() - process_queue_idle_since
            wait_period = 15  # 5 minutes in seconds

            if idle_duration < wait_period:
                # Still within 10-minute wait period
                remaining_time = wait_period - idle_duration
                celery_logger.info(f"Verify Queue Task ({request_id}): process_queue idle for {idle_duration:.0f}s. Waiting {remaining_time:.0f}s more before verification... (Attempt {self.request.retries + 1}/{self.max_retries + 1})")
                raise self.retry(countdown=15)

            # AND Logic: Step 3 - process_queue has been idle for 10+ minutes, proceed with verification
            celery_logger.info(f"Verify Queue Task ({request_id}): process_queue has been idle for {idle_duration:.0f}s ({idle_duration/60:.1f} minutes). Starting OCR verification using qwen3-vl:8b-thinking.")

            # Connect to database
            conn = psycopg2.connect(
                host="localhost",
                port=5432,
                database="celery_results",
                user="celery_user",
                password="tryAndTouchThisBitch"
            )
            cursor = conn.cursor()

            # Retrieve OCR results from database
            select_query = """
            SELECT request_id, s3_path, customer_id, config_template_id, callback_url,
                raw_text, final_json, creator, created_at, flow_type, image_paths, document_id
            FROM ocr_results
            WHERE request_id = %s;
            """
            cursor.execute(select_query, (request_id,))
            row = cursor.fetchone()

            if not row:
                celery_logger.error(f"Verify Queue Task ({request_id}): No results found in database.")
                cursor.close()
                conn.close()
                # Retry in case save_results_to_db_task is still running
                celery_logger.warning(f"Verify Queue Task ({request_id}): Retry {self.request.retries + 1}/{self.max_retries + 1} - Database record not found")
                raise self.retry(countdown=60, exc=Exception("Database record not found"))

            # Parse results
            (req_id, s3_path, customer_id, config_template_id, callback_url,
            raw_text, final_json_str, creator, created_at, flow_type, image_paths, document_id) = row

            final_json = json.loads(final_json_str) if isinstance(final_json_str, str) else final_json_str

            # Check if document has been manually verified (checkstatus = 2) in remote postgres
            if document_id is not None:
                try:
                    celery_logger.info(f"Verify Queue Task ({request_id}): Checking manual verification status for document_id={document_id}, customer_id={customer_id}")

                    # Connect to remote postgres
                    import os
                    remote_conn = psycopg2.connect(
                        host=os.getenv("POSTGRES_HOST", "172.16.30.50"),
                        port=5432,
                        database=os.getenv("POSTGRES_DB", "digi_ocr_ocr_cq"),
                        user=os.getenv("POSTGRES_USER", "user"),
                        password=os.getenv("POSTGRES_PW", "Cntt@2025!@#")
                    )
                    remote_cursor = remote_conn.cursor()

                    # Query checkstatus
                    check_query = """
                    SELECT d.checkstatus
                    FROM documents d
                    WHERE d.status = 1 AND d.companyid = %s AND d.id = %s
                    """
                    remote_cursor.execute(check_query, (customer_id, document_id))
                    check_row = remote_cursor.fetchone()

                    remote_cursor.close()
                    remote_conn.close()

                    if check_row:
                        checkstatus = check_row[0]
                        celery_logger.info(f"Verify Queue Task ({request_id}): Document checkstatus = {checkstatus}")

                        if checkstatus == 2:
                            # Document đã được check thủ công, skip verification
                            celery_logger.info(f"Verify Queue Task ({request_id}): Document already manually verified (checkstatus=2). Skipping LLM verification.")
                            cursor.close()
                            conn.close()

                            # Set flag to skip resend_webhook
                            context["verification_skipped"] = True
                            context["verification_skipped_reason"] = "Document manually verified (checkstatus=2)"
                            return context
                    else:
                        celery_logger.warning(f"Verify Queue Task ({request_id}): Document not found in remote database or status != 1")

                except Exception as remote_check_error:
                    # Nếu không kết nối được remote postgres, vẫn tiếp tục verification bình thường
                    celery_logger.warning(f"Verify Queue Task ({request_id}): Failed to check remote checkstatus: {remote_check_error}. Proceeding with verification.")
            else:
                celery_logger.info(f"Verify Queue Task ({request_id}): No document_id, proceeding with verification.")

            # Track verification attempt
            try:
                cursor.execute(
                    "UPDATE ocr_results SET verification_attempts = verification_attempts + 1 WHERE request_id = %s",
                    (request_id,)
                )
                conn.commit()
                celery_logger.info(f"Verify Queue Task ({request_id}): Verification attempt #{self.request.retries + 1}")
            except Exception as track_error:
                celery_logger.warning(f"Failed to track verification attempt: {track_error}")

            celery_logger.info(f"Verify Queue Task ({request_id}): Loaded OCR results from DB.")
            celery_logger.info(f"Image paths: {image_paths}")

            # --- DETAIL_VERIFY_CHECK: Lọc file trước khi verify ---
            detail_verify = os.getenv("DETAIL_VERIFY_CHECK", "true").lower() == "true"

            if not detail_verify:
                KEY_FIELD_NAMES = [
                    "Số, ký hiệu",
                    "Ngày tháng",
                    "Tên loại và trích yếu",
                    "Tác giả",
                    "Tờ số",
                ]

                empty_count = 0
                low_confidence = False

                for field in final_json.get("fields", []):
                    fname = field.get("Name", "")
                    if not any(key in fname for key in KEY_FIELD_NAMES):
                        continue

                    fvalue = str(field.get("Value", "")).strip()
                    fpercent = field.get("Percent", 0)

                    # Trường TLVTY = "Thể loại\nTrích yếu" - cần đủ cả 2 thành phần
                    if "Tên loại và trích yếu" in fname:
                        parts = fvalue.split("\n") if fvalue else []
                        the_loai = parts[0].strip() if len(parts) > 0 else ""
                        trich_yeu = parts[1].strip() if len(parts) > 1 else ""
                        if not the_loai or not trich_yeu:
                            empty_count += 1
                            celery_logger.info(
                                f"Verify Queue Task ({request_id}): TLVTY incomplete - "
                                f"THELOAI='{the_loai}', VV='{trich_yeu}'"
                            )
                        elif len(trich_yeu.split(" ")) <= 2:
                            empty_count += 1
                            celery_logger.info(
                                f"Verify Queue Task ({request_id}): TLVTY too short - "
                                f"THELOAI='{the_loai}', VV='{trich_yeu}'"
                            )
                    elif not fvalue:
                        empty_count += 1

                    if fpercent < 90:
                        low_confidence = True

                needs_verify = (empty_count > 2) or low_confidence

                if not needs_verify:
                    celery_logger.info(
                        f"Verify Queue Task ({request_id}): DETAIL_VERIFY_CHECK=false "
                        f"- OCR quality OK (empty={empty_count}/5, all confidence>=90%). "
                        f"Skipping LLM verification."
                    )
                    cursor.close()
                    conn.close()
                    return context
                else:
                    celery_logger.info(
                        f"Verify Queue Task ({request_id}): DETAIL_VERIFY_CHECK=false "
                        f"- OCR quality LOW (empty={empty_count}/5, low_confidence={low_confidence}). "
                        f"Proceeding with LLM verification."
                    )

            # Check if we have image paths
            if not image_paths or len(image_paths) == 0:
                celery_logger.warning(f"Verify Queue Task ({request_id}): No image paths found, skipping verification.")
                cursor.close()
                conn.close()
                return context

            # Group fields by page number to optimize image processing
            import base64
            from collections import defaultdict

            fields_by_page = defaultdict(list)
            all_fields_dict = {}  # Changed: collect ALL fields for verification
            if "fields" in final_json:
                for field in final_json["fields"]:
                    page_num = field.get("Page", 1)  # Default to page 1 if not specified
                    field_name = field.get("Name", "")
                    field_value = field.get("Value", "")
                    if field_name:  # Changed: only check field_name, not field_value
                        fields_by_page[page_num].append({
                            "name": field_name,
                            "value": field_value,  # Include even if empty
                            "code": field.get("Code", "")
                        })
                        all_fields_dict[field_name] = field_value  # Changed: store all fields

            # Get unique pages that have fields
            pages_with_fields = sorted(fields_by_page.keys())
            celery_logger.info(f"Verify Queue Task ({request_id}): Pages with fields: {pages_with_fields}")

            if not pages_with_fields:
                celery_logger.warning(f"Verify Queue Task ({request_id}): No fields found for verification, skipping.")
                cursor.close()
                conn.close()
                return context

            # Encode only images for pages with fields
            # Encode images for pages with fields (usually page 1 + page with signature)
            images_b64 = []
            pages_to_verify = []

            for page_num in pages_with_fields:
                # Page numbers are 1-indexed, image_paths array is 0-indexed
                image_index = page_num - 1

                if image_index < 0 or image_index >= len(image_paths):
                    celery_logger.warning(f"Verify Queue Task ({request_id}): Page {page_num} index out of range, skipping.")
                    continue

                image_path = image_paths[image_index]

                if not os.path.exists(image_path):
                    celery_logger.warning(f"Verify Queue Task ({request_id}): Image not found: {image_path}, skipping page {page_num}.")
                    continue

                celery_logger.info(f"Verify Queue Task ({request_id}): Encoding page {page_num}: {image_path}")

                with open(image_path, "rb") as img_file:
                    img_b64 = base64.b64encode(img_file.read()).decode("utf-8")
                    images_b64.append(img_b64)
                    pages_to_verify.append(page_num)

            if not images_b64:
                celery_logger.warning(f"Verify Queue Task ({request_id}): No images could be encoded, skipping verification.")
                cursor.close()
                conn.close()
                return context
            # Changed: Use all_fields_dict (includes ALL fields, even empty ones)
            celery_logger.info(f"Verify Queue Task ({request_id}): Verifying {len(pages_to_verify)} pages: {pages_to_verify}")
            celery_logger.info(f"Verify Queue Task ({request_id}): Total fields for verification: {len(all_fields_dict)}")
            celery_logger.info(f"Verify Queue Task ({request_id}): Fields for verification: {all_fields_dict}")

            # Create verification prompt with page information
            page_info = f"Đang kiểm tra trang {', '.join(map(str, pages_to_verify))} trong tổng số {len(image_paths)} trang. " if len(pages_to_verify) > 1 else ""
            prompt = (
                f"Hệ thống OCR đã trích xuất được các thông tin từ hình ảnh như sau: "
                f"{json.dumps(all_fields_dict, ensure_ascii=False)}. "
                "\n\nYÊU CẦU: Kiểm tra lại và Trả về JSON object chứa thông tin đã được kiểm chứng/sửa đổi.\n\n"
                "QUAN TRỌNG VỀ TÊN TRƯỜNG:\n"
                "- BẮT BUỘC: Sử dụng CHÍNH XÁC các tên trường (keys) từ JSON phía trên (giữ nguyên dấu tiếng Việt, khoảng trắng, dấu phẩy)\n"
                "- ĐỪNG đổi tên trường thành snake_case (ví dụ: ĐỪNG đổi 'Số, ký hiệu' thành 'so_ky_hieu')\n"
                "- ĐỪNG bỏ dấu tiếng Việt trong tên trường\n"
                "- Ví dụ: Nếu input có 'Số, ký hiệu', output PHẢI là 'Số, ký hiệu' (không phải 'so_ky_hieu')\n\n"
                "- Nếu một trường có giá trị rỗng ('') thì cố gắng tìm thông tin đó trong ảnh và điền vào\n"
            )

            # Prepare payload for qwen3-vl:4b-thinking with multiple images


                        #             - Người ký: Họ và tên người ký văn bản (thường ở cuối văn bản, bên phải).
                        # - Độ Mật: Mức độ bảo mật như Mật, Tối Mật, Tuyệt Mật (nếu có dấu mật ở dưới Số văn bản). Nếu không có thì ghi "Thường".
                        # - Bản gốc/Bản chính: Xác định văn bản là bản chính hay bản sao (thường có dấu hiệu Bản chính hoặc Bản sao trên văn bản). giá trị true nếu là bản gốc/chính.
                        # - Bản sao: Nếu là bản chính thì giá trị này là false
            payload = {
                "model": "qwen3-vl:8b-thinking",
                "messages": [
                    {
                        "role": "system",
                        "content": """Bạn là một trợ lý AI chuyên kiểm định thông tin OCR từ ảnh văn bản. Hãy tuân thủ nguyên tắc không bịa đặt thông tin nếu hình ảnh không có thông tin.
                        CÁC TRƯỜNG THÔNG TIN CẦN KIỂM ĐỊNH:
                        - Tác giả/Cơ quan ban hành: Tên cơ quan, tổ chức, đơn vị, phòng ban, đảng ủy khối ... phát hành văn bản (thường nằm ở góc trên bên trái có thể là 1 dòng hoặc 2 dòng. Nếu có nhiều dòng thì lấy tất cả).
                        - Số, ký hiệu: Mã số định danh văn bản do cơ quan ban hành quy định (ví dụ: 314-CV/PPTU, 40/TB-TGV), thường ở góc trên bên trái văn bản, dưới Cơ quan ban hành. Đừng nhầm lẫn với Mẫu số, Biểu số ở góc phải.
                        - Ngày tháng: Ngày phát hành văn bản (thường ở phía dưới Quốc hiệu, tiêu ngữ), luôn cho ra định dạng ngày/tháng/năm nếu không có thông tin ngày hoặc tháng hoặc năm thì thay bằng 0, ví dụ 00/00/0000.
                        - Tên loại và trích yếu: Thể loại văn bản và nội dung chính (trích yếu) của văn bản. Ví dụ như Thông báo Thay đổi chính sách, Quyết định về việc thay đổi nhân sự, Công văn về việc mời họp,
                        Báo cáo kết quả tổng kết 6 tháng đầu năm, Sổ cái chi tiêu Quý I năm 2023 v.v. (THỂ LOẠI thường in HOA và đậm ở giữa trang, Trích yếu là Tóm tắt nội dung văn bản, thường đi ngay sau thể loại.
                        Nếu thể loại là "Công văn", trích yếu thường nằm trong phần "Về việc..." hoặc "V/v.... ở dưới số văn bản).
                        - Tờ số: Số thứ tự tờ của văn bản (thường ghi bằng chữ viết tay ở góc phải văn bản).

                        Hãy sử dụng kiến thức ngôn ngữ tự nhiên và hiểu biết về cấu trúc văn bản hành chính Việt Nam để kiểm định và hiệu chỉnh các thông tin này một cách chính xác nhất. Chỉ sửa những gì thực sự sai, không thêm thông tin không có trong ảnh.

                        QUAN TRỌNG VỀ FORMAT:
                        - CHỈ trả về JSON object
                        - Chain of Thought NGẮN GỌN NHẤT, không giải thích, HẠN CHẾ WAIT
                        - BẮT BUỘC: Sử dụng CHÍNH XÁC tên trường (keys) từ JSON input (giữ nguyên dấu, khoảng trắng, dấu phẩy)
                        - VÍ DỤ: Nếu input có "Số, ký hiệu" thì output PHẢI dùng "Số, ký hiệu" (KHÔNG được đổi thành "so_ky_hieu" hay bất kỳ dạng nào khác)"""
                    },
                    {
                        "role": "user",
                        "content": prompt,
                        "images": images_b64  # Send images for relevant pages (page 1 + pages with fields like signature)
                    }
                ],
                "stream": False,
                "options": {
                    "num_ctx": 5000,
                    "num_predict": 5000,
                    "temperature": 0.0
                }
            }

            celery_logger.info(f"Verify Queue Task ({request_id}): Sending {len(images_b64)} images to Ollama for verification (pages: {pages_to_verify}, total document pages: {len(image_paths)}).")

            # Call qwen3-vl:8b-thinking API
            ollama_url = os.getenv("OLLAMA_API_URL", "http://172.16.30.69:11434/api/chat")
            headers = {"Content-Type": "application/json"}

            celery_logger.info(f"Verify Queue Task ({request_id}): Sending verification request to Ollama at {ollama_url}")

            response = requests.post(
                ollama_url,
                headers=headers,
                data=json.dumps(payload),
                timeout=600
            )

            if response.status_code != 200:
                celery_logger.error(f"Verify Queue Task ({request_id}): Ollama API error: {response.status_code} - {response.text}")
                cursor.close()
                conn.close()
                # Retry instead of silently returning context
                celery_logger.warning(f"Verify Queue Task ({request_id}): Retry {self.request.retries + 1}/{self.max_retries + 1} - Ollama API error")
                raise self.retry(countdown=10, exc=Exception(f"Ollama API error: {response.status_code}"))

            # Parse response - ALWAYS get JSON from 'content', not 'thinking'
            response_data = response.json()

            # Log full response structure for debugging
            celery_logger.info(f"Verify Queue Task ({request_id}): Raw Ollama response keys: {list(response_data.keys())}")

            verified_content = response_data.get("message", {}).get("content", "").strip()

            # Check if content is empty
            if not verified_content:
                celery_logger.error(f"Verify Queue Task ({request_id}): Ollama returned empty content!")
                celery_logger.error(f"Verify Queue Task ({request_id}): Full response: {json.dumps(response_data, ensure_ascii=False)}")
                celery_logger.error(f"Verify Queue Task ({request_id}): Using original OCR data without verification")

                # Don't retry, use original OCR data immediately
                verified_json = final_json
                verification_successful = False

                # DON'T update verified_json column - leave it NULL so resend_webhook knows verification failed
                # Just log verification error
                try:
                    update_error_query = """
                    UPDATE ocr_results
                    SET verification_error = %s
                    WHERE request_id = %s;
                    """
                    cursor.execute(update_error_query, ("Ollama returned empty content", request_id))
                    conn.commit()
                except Exception as db_error:
                    celery_logger.warning(f"Failed to save verification error: {db_error}")

                cursor.close()
                conn.close()

                celery_logger.warning(f"Verify Queue Task ({request_id}): Verification failed (empty content). NOT updating verified_json column.")

                # Update context with results
                context["final_json"] = verified_json
                context["verified"] = verification_successful  # False

                return context

            celery_logger.info(f"Verify Queue Task ({request_id}): Received verification response.")
            celery_logger.info(f"JSON đưa vào prompt: {json.dumps(all_fields_dict, ensure_ascii=False)}")
            celery_logger.info(f"Response content length: {len(verified_content)} chars")
            celery_logger.info(f"Response content (first 500 chars): {verified_content}")

            # Extract JSON from response
            import re
            verified_json = {}
            verification_successful = False  # Track if verification succeeded - MOVED HERE

            def sanitize_field_value(field_name: str, value: str) -> str:
                """
                Sanitize field values returned from Vision LLM.
                Removes common formatting issues like extra spaces, dots, and prefixes.
                """
                if not isinstance(value, str):
                    return value

                # Remove leading/trailing whitespace
                cleaned = value.strip()

                # For "Số văn bản" or "Số, ký hiệu" fields
                if any(keyword in field_name for keyword in ["Số văn bản", "Số, ký hiệu", "Mã số", "Ký hiệu"]):
                    # Remove prefix "Số:", "SỐ:", "Số ", "SỐ " at the beginning
                    cleaned = re.sub(r'^(Số|SỐ)\s*:?\s*', '', cleaned, flags=re.IGNORECASE)

                    # Remove multiple consecutive dots with spaces around them (like "12 ..19" -> "1219", "12. .19" -> "1219")
                    # Pattern: optional space + dot + (space + dot)+ + optional space
                    cleaned = re.sub(r'\s*\.(\s*\.)+\s*', '', cleaned)

                    # Replace multiple spaces with single space
                    cleaned = re.sub(r'\s+', ' ', cleaned)

                    # Remove spaces around slashes and dashes (optional, for consistency)
                    # "123 - CV / ABC" -> "123-CV/ABC"
                    cleaned = re.sub(r'\s*([/-])\s*', r'\1', cleaned)

                    # Remove trailing/leading spaces again after all replacements
                    cleaned = cleaned.strip()
                elif any(keyword in field_name for keyword in ["Tác giả", "Cơ quan ban hành"]):
                    # For "Tác giả" or "Cơ quan ban hành" fields, normalize using CO_QUAN_LIST
                    from app.config import CO_QUAN_LIST
                    # Tạo biến thể cho từng cơ quan
                    CO_QUAN_VARIANTS = [variants(name) for name in CO_QUAN_LIST]
                    cleaned = process_text(cleaned, CO_QUAN_VARIANTS)
                    cleaned = cleaned.upper()
                elif any(keyword in field_name for keyword in ["Tên loại và trích yếu", "Thể loại và trích yếu"]):
                    # 
                    cleaned = insert_newline_after_title(cleaned)
                else:
                    # Replace multiple spaces with single space
                    cleaned = re.sub(r'\s+', ' ', cleaned)

                return cleaned

            try:
                # Try to parse JSON from response
                # Method 1: Try parsing entire content as JSON directly (if prompt requires JSON only)
                try:
                    verified_fields = json.loads(verified_content)
                    celery_logger.info(f"Verify Queue Task ({request_id}): Parsed entire content as JSON (length: {len(verified_content)} chars)")
                except json.JSONDecodeError:
                    # Method 2: Extract JSON using regex (similar to test_ollama.py)
                    # Use greedy match to get full JSON object including nested structures
                    match = re.search(r'\{.*\}', verified_content, re.DOTALL)

                    if match:
                        json_text = match.group(0)
                        celery_logger.info(f"Verify Queue Task ({request_id}): Extracted JSON using regex from position {match.start()}-{match.end()}")
                        verified_fields = json.loads(json_text)
                    else:
                        # No JSON found
                        celery_logger.error(f"Verify Queue Task ({request_id}): Could not extract JSON from verification response")
                        celery_logger.error(f"Verify Queue Task ({request_id}): Using original OCR data without verification")
                        verified_json = final_json
                        verification_successful = False
                        # Skip to update database
                        raise ValueError("No JSON found in response")

                # If we get here, we have valid verified_fields
                celery_logger.info(f"Verify Queue Task ({request_id}): Parsed verified JSON (raw): {verified_fields}")

                # Sanitize all field values
                sanitized_fields = {}
                for field_name, field_value in verified_fields.items():
                    sanitized_value = sanitize_field_value(field_name, field_value)
                    if sanitized_value != field_value:
                        celery_logger.info(f"Sanitized '{field_name}': '{field_value}' -> '{sanitized_value}'")
                    sanitized_fields[field_name] = sanitized_value

                celery_logger.info(f"Verify Queue Task ({request_id}): Sanitized verified JSON: {sanitized_fields}")

                # Function to normalize field names for fuzzy matching
                def normalize_field_name(name: str) -> str:
                    """
                    Normalize field name to snake_case without diacritics for fuzzy matching.
                    Example: "Số, ký hiệu" -> "so_ky_hieu"
                    """
                    import unicodedata
                    # Remove diacritics
                    name_nfd = unicodedata.normalize('NFD', name)
                    name_no_diacritics = ''.join(c for c in name_nfd if unicodedata.category(c) != 'Mn')
                    # Convert to lowercase and replace non-alphanumeric with underscore
                    normalized = re.sub(r'[^a-z0-9]+', '_', name_no_diacritics.lower())
                    # Remove leading/trailing underscores
                    normalized = normalized.strip('_')
                    return normalized

                # Create mapping from normalized names to original names
                normalized_to_original = {}
                for field_name in sanitized_fields.keys():
                    normalized = normalize_field_name(field_name)
                    normalized_to_original[normalized] = field_name

                celery_logger.info(f"Verify Queue Task ({request_id}): Normalized key mapping: {normalized_to_original}")

                # Update fields in final_json with verified values
                if "fields" in final_json:
                    for field in final_json["fields"]:
                        field_name = field.get("Name", "")
                        matched_key = None

                        # Try exact match first
                        if field_name in sanitized_fields:
                            matched_key = field_name
                        else:
                            # Try fuzzy match using normalized names
                            normalized_field = normalize_field_name(field_name)
                            if normalized_field in normalized_to_original:
                                matched_key = normalized_to_original[normalized_field]
                                celery_logger.info(f"Fuzzy matched '{field_name}' -> '{matched_key}' via normalized '{normalized_field}'")

                        if matched_key:
                            old_value = field.get("Value", "")
                            new_value = sanitized_fields[matched_key]
                            if old_value != new_value:
                                celery_logger.info(f"Field '{field_name}' updated: '{old_value}' -> '{new_value}'")
                                field["Value"] = new_value

                verified_json = final_json
                verification_successful = True  # Mark as successful

            except ValueError as ve:
                # ValueError raised when no JSON found in response
                # verified_json already set to final_json above
                # verification_successful already set to False
                pass
            except json.JSONDecodeError as e:
                # JSON parsing failed - log error and continue with original OCR data
                celery_logger.error(f"Verify Queue Task ({request_id}): JSON parsing failed: {e}")
                celery_logger.error(f"Verify Queue Task ({request_id}): Using original OCR data without verification")
                verified_json = final_json  # Use original OCR data
                verification_successful = False
            except Exception as e:
                # Other exceptions during parsing - log error and continue with original OCR data
                celery_logger.error(f"Verify Queue Task ({request_id}): Error parsing verification response: {e}")
                celery_logger.error(f"Verify Queue Task ({request_id}): Using original OCR data without verification")
                verified_json = final_json  # Use original OCR data
                verification_successful = False

            # Update database - ONLY save to verified_json column if verification succeeded
            if verification_successful:
                update_query = """
                UPDATE ocr_results
                SET verified_json = %s,
                    verified_at = CURRENT_TIMESTAMP
                WHERE request_id = %s;
                """
                cursor.execute(update_query, (json.dumps(verified_json), request_id))
                conn.commit()
                celery_logger.info(f"Verify Queue Task ({request_id}): Verification complete. Updated DB with verified results.")
            else:
                # Don't update verified_json column - leave it NULL
                # Save error message for debugging
                try:
                    update_error_query = """
                    UPDATE ocr_results
                    SET verification_error = %s
                    WHERE request_id = %s;
                    """
                    cursor.execute(update_error_query, ("JSON parsing or validation failed", request_id))
                    conn.commit()
                except Exception as db_error:
                    celery_logger.warning(f"Failed to save verification error: {db_error}")

                celery_logger.warning(f"Verify Queue Task ({request_id}): Verification failed. NOT updating verified_json column (will remain NULL).")

            cursor.close()
            conn.close()

            # Update context with results
            context["final_json"] = verified_json
            context["verified"] = verification_successful  # True if verified, False if using original

            return context

        except self.MaxRetriesExceededError as max_retry_error:
            # Max retries exceeded - send error webhook and mark as failed
            error_msg = f"Verification failed permanently after {self.max_retries + 1} attempts"
            celery_logger.error(f"Verify Queue Task ({request_id}): {error_msg}")

            # Save error to database
            try:
                conn = psycopg2.connect(
                    host="localhost",
                    port=5432,
                    database="celery_results",
                    user="celery_user",
                    password="tryAndTouchThisBitch"
                )
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE ocr_results SET verification_error = %s WHERE request_id = %s",
                    (error_msg, request_id)
                )
                conn.commit()
                cursor.close()
                conn.close()
            except Exception as db_error:
                celery_logger.error(f"Failed to save verification error to database: {db_error}")

            # Send error webhook inline
            try:
                callback_url = context.get("callback_url", "")
                if callback_url:
                    from app.models import OCRWebhookResponse, OCRMetaResponse, OCRDataResponse

                    webhook_data = OCRWebhookResponse(
                        meta=OCRMetaResponse(
                            error_code=500,
                            error_message="Verification failed: Maximum retries exceeded"
                        ),
                        data=OCRDataResponse(
                            path=context.get("s3_path", ""),
                            raw_text=context.get("raw_text", ""),
                            type_document=context.get("config_template_id", 0),
                            creator=context.get("creator", "system"),
                            created_at=context.get("created_at", ""),
                            json=context.get("final_json", {}),
                            verified=False,  # Explicitly mark as unverified
                            document_id=context.get("document_id")
                        ),
                        request_id=request_id
                    )

                    response = requests.post(callback_url, json=webhook_data.dict(), timeout=30)
                    celery_logger.info(f"Error webhook sent to {callback_url}: {response.status_code}")
            except Exception as webhook_error:
                celery_logger.error(f"Failed to send error webhook: {webhook_error}")

            # Mark verification as failed in context and continue chain (skip resend_webhook)
            context["verification_failed"] = True
            return context

        except Exception as e:
            # Unexpected exception - re-raise to trigger retry
            celery_logger.error(f"Verify Queue Task ({request_id}) failed: {e}", exc_info=True)
            raise

        # finally:
        #     import os
        #     if temp_folder and os.path.exists(temp_folder):
        #         try:
        #             shutil.rmtree(temp_folder)
        #             celery_logger.info(f"Webhook Task ({request_id}): Cleaned up temp folder {temp_folder}.")
        #         except Exception as cleanup_error:
        #             celery_logger.error(f"Webhook Task ({request_id}): Cleanup failed for {temp_folder}: {cleanup_error}")
        #     if torch.cuda.is_available():
        #         torch.cuda.empty_cache()
        #     gc.collect()
    else:
        # For non-chinhly flow types, skip verification but still return context
        # so the chain can continue to resend_webhook_task
        celery_logger.info(f"Verify Queue Task ({request_id}): flow_type='{flow_type}' - skipping verification, passing through.")
        return context
# ==============================================================================
#  TASK 7: Resend Webhook Task
# ==============================================================================
@celery_app.task(bind=True, name="resend_webhook_task", max_retries=3)
def resend_webhook_task(self, context: dict):
    """
    Retrieves saved OCR results from database and resends webhook.
    This ensures verification/double-check of the results.

    IMPORTANT: This task ALWAYS sends a webhook to notify verification status.
    - verified=True: Verification succeeded, data was checked/corrected
    - verified=False: Verification failed or didn't run, using original OCR data
    """
    request_id = context.get("request_id", self.request.id)
    temp_folder = context.get("temp_folder")
    flow_type = context.get("flow_type", "unknown")

    celery_logger.info(f"Resend Webhook Task ({request_id}): Starting (flow_type={flow_type})")

    # Check if verification failed permanently (max retries exceeded)
    # In this case, error webhook was already sent by verify_queue_task
    if context.get("verification_failed", False):
        celery_logger.info(f"Resend Webhook Task ({request_id}): Verification failed permanently - error webhook already sent by verify_queue_task, skipping duplicate")
        return context

    # Check if verification was skipped due to manual check
    if context.get("verification_skipped", False):
        reason = context.get("verification_skipped_reason", "Unknown reason")
        celery_logger.info(f"Resend Webhook Task ({request_id}): Verification skipped ({reason}), no second webhook needed")
        return context

    try:
        celery_logger.info(f"Resend Webhook Task ({request_id}): Retrieving results from local database.")

        # Connect to local PostgreSQL database (same as Celery result backend)
        conn = psycopg2.connect(
            host="localhost",
            port=5432,
            database="celery_results",
            user="celery_user",
            password="tryAndTouchThisBitch"
        )
        cursor = conn.cursor()

        # Retrieve saved results including verified_json
        select_query = """
        SELECT request_id, s3_path, customer_id, config_template_id, callback_url,
               raw_text, final_json, verified_json, creator, created_at, flow_type, document_id
        FROM ocr_results
        WHERE request_id = %s;
        """
        cursor.execute(select_query, (request_id,))
        row = cursor.fetchone()

        if not row:
            raise ValueError(f"No results found in database for request_id: {request_id}")

        # Parse results
        (req_id, s3_path, customer_id, config_template_id, callback_url,
         raw_text, final_json_str, verified_json_str, creator, created_at, flow_type, document_id) = row

        cursor.close()
        conn.close()

        # Parse JSON - use verified_json if available, otherwise use final_json
        final_json = json.loads(final_json_str) if isinstance(final_json_str, str) else final_json_str

        # Validate verified_json exists and is not empty/null
        used_verified_data = False

        if verified_json_str and verified_json_str != 'null':
            try:
                verified_json = json.loads(verified_json_str) if isinstance(verified_json_str, str) else verified_json_str
                if verified_json:  # Check it's not empty dict
                    final_json = verified_json
                    used_verified_data = True
                    celery_logger.info(f"Resend Webhook Task ({request_id}): ✓ verified_json found in database → using verified/corrected results")
            except json.JSONDecodeError as e:
                celery_logger.warning(f"Resend Webhook Task ({request_id}): Failed to parse verified_json: {e}, using final_json")
        else:
            celery_logger.info(f"Resend Webhook Task ({request_id}): verified_json is NULL/empty in database → verification failed, using original OCR data")

        # Determine verified flag based on flow_type
        # For chinhly flow: Always verified=True (verification step was attempted/completed)
        # For other flows: verified=False (no verification)
        if flow_type == "chinhly":
            is_verified = True
            if used_verified_data:
                celery_logger.info(f"Resend Webhook Task ({request_id}): Sending verified=True (verification succeeded, using corrected data)")
            else:
                celery_logger.warning(f"Resend Webhook Task ({request_id}): Sending verified=True (verification failed, using original OCR data)")
        else:
            is_verified = False
            celery_logger.info(f"Resend Webhook Task ({request_id}): Non-chinhly flow → sending verified=False")

        # Validate callback_url
        if not callback_url:
            celery_logger.warning(f"Resend Webhook Task ({request_id}): callback_url is empty, cannot send webhook!")
            return context

        # Prepare webhook data
        # Determine error message based on verification result
        if flow_type == "chinhly":
            if used_verified_data:
                error_message = "Xác minh OCR thành công! (Resend)"
            else:
                error_message = "Xác minh OCR hoàn thành! (Sử dụng kết quả gốc)"
        else:
            error_message = "OCR hoàn thành (Không xác minh)"

        webhook_data = OCRWebhookResponse(
            meta=OCRMetaResponse(
                error_code=200,
                error_message=error_message
            ),
            data=OCRDataResponse(
                path=s3_path,
                raw_text=raw_text,
                type_document=config_template_id,
                creator=creator,
                created_at=created_at,
                json=final_json,
                verified=is_verified,  # True for chinhly (regardless of success), False for other flows
                document_id=document_id
            ),
            request_id=req_id
        ).dict()

        celery_logger.info(f"Resend Webhook Task ({request_id}): Sending webhook to {callback_url} with verified={is_verified}")
        send_webhook_sync(callback_url, webhook_data)
        celery_logger.info(f"Resend Webhook Task ({request_id}): ✓ Webhook sent successfully (verified={is_verified}, error_code=200)")

        # Return the full context
        return context

    except Exception as e:
        celery_logger.error(f"Resend Webhook Task ({request_id}) failed: {e}", exc_info=True)
        if self.request.retries < self.max_retries:
            celery_logger.warning(f"Resend Webhook Task ({request_id}): Retry {self.request.retries + 1}/{self.max_retries + 1} in 40 seconds...")
            raise self.retry(exc=e, countdown=40)
        else:
            celery_logger.error(f"Resend Webhook Task ({request_id}): ✗ Failed permanently after {self.max_retries + 1} attempts - NO WEBHOOK SENT!")
            celery_logger.error(f"Resend Webhook Task ({request_id}): User will NOT receive verification results webhook!")
            # Still return context so the chain can complete
            return context
    finally:
        if temp_folder and os.path.exists(temp_folder):
            try:
                shutil.rmtree(temp_folder)
                celery_logger.info(f"Webhook Task ({request_id}): Cleaned up temp folder {temp_folder}.")
            except Exception as cleanup_error:
                celery_logger.error(f"Webhook Task ({request_id}): Cleanup failed for {temp_folder}: {cleanup_error}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
