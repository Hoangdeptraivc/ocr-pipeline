from celery import Celery
from kombu import Exchange, Queue
import os


from dotenv import load_dotenv
load_dotenv()

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND")
if not CELERY_BROKER_URL or not CELERY_RESULT_BACKEND:
    raise ValueError("CELERY_BROKER_URL and CELERY_RESULT_BACKEND must be set.")

celery_app = Celery(
    "worker",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
    include=['app.tasks']
)

# --- NEW Simplified Queue setup for the 3-stage pipeline ---
prepare_exchange = Exchange('prepare_exchange', type='direct')
process_exchange = Exchange('process_exchange', type='direct')
webhook_exchange = Exchange('webhook_exchange', type='direct')
db_exchange = Exchange('db_exchange', type='direct')
verify_exchange = Exchange('verify_exchange', type='direct')

celery_app.conf.task_queues = (
    Queue('prepare_queue', prepare_exchange, routing_key='prepare_task'),
    Queue('process_queue', process_exchange, routing_key='process_task'),
    Queue('webhook_queue', webhook_exchange, routing_key='webhook_task'),
    Queue('db_queue', db_exchange, routing_key='db_task'),
    Queue('verify_queue', verify_exchange, routing_key='verify_task'),
)

# --- NEW Simplified Routes ---
celery_app.conf.task_routes = {
    'routing_and_preparation_task': {'queue': 'prepare_queue', 'routing_key': 'prepare_task'},
    'dispatch_and_process_task': {'queue': 'process_queue', 'routing_key': 'process_task'},
    'send_webhook_task': {'queue': 'webhook_queue', 'routing_key': 'webhook_task'},
    'save_results_to_db_task': {'queue': 'db_queue', 'routing_key': 'db_task'},
    'verify_queue_task': {'queue': 'verify_queue', 'routing_key': 'verify_task'},
    'resend_webhook_task': {'queue': 'webhook_queue', 'routing_key': 'webhook_task'},
}

# --- Other Celery settings ---
celery_app.conf.update(
    task_track_started=True,
    broker_connection_retry_on_startup=True,
    database_engine_options={'pool_recycle': 3600},

    # Prefetch & acks_late: cho phép trả task về RabbitMQ khi pause/stop
    worker_prefetch_multiplier=1,   # Chỉ lấy 1 task/process (mặc định 4)
    task_acks_late=True,            # Acknowledge SAU khi hoàn thành (không phải khi nhận)
    task_reject_on_worker_lost=True,  # Worker chết → task trả về RabbitMQ
)
