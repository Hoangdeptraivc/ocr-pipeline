#!/usr/bin/env python3
"""
Alternative approach: Check RabbitMQ queue length directly using Management API
"""
import requests
from requests.auth import HTTPBasicAuth

def check_process_queue_length():
    """
    Check number of messages in process_queue using RabbitMQ Management API.
    Returns: (ready, unacked) tuple
    """
    # RabbitMQ Management API endpoint
    rabbitmq_host = "localhost"
    rabbitmq_port = 15672  # Default management port
    username = "guest"
    password = "guest"
    vhost = "/"  # URL encode if needed: %2F
    queue_name = "process_queue"

    url = f"http://{rabbitmq_host}:{rabbitmq_port}/api/queues/{vhost}/{queue_name}"

    try:
        response = requests.get(
            url,
            auth=HTTPBasicAuth(username, password),
            timeout=5
        )

        if response.status_code == 200:
            queue_info = response.json()
            ready = queue_info.get("messages_ready", 0)  # Messages waiting to be consumed
            unacked = queue_info.get("messages_unacknowledged", 0)  # Messages being processed
            total = queue_info.get("messages", 0)  # Total messages

            print(f"Queue: {queue_name}")
            print(f"  Ready: {ready}")
            print(f"  Unacknowledged: {unacked}")
            print(f"  Total: {total}")

            return ready, unacked
        else:
            print(f"Error: {response.status_code} - {response.text}")
            return None, None

    except Exception as e:
        print(f"Error checking RabbitMQ: {e}")
        return None, None


# Usage in verify_queue_task:
"""
@celery_app.task(bind=True, name="verify_queue_task", max_retries=10)
def verify_queue_task(self, context: dict):
    request_id = context.get("request_id", self.request.id)

    try:
        # Check RabbitMQ queue length
        import requests
        from requests.auth import HTTPBasicAuth

        url = "http://localhost:15672/api/queues/%2F/process_queue"
        response = requests.get(url, auth=HTTPBasicAuth("guest", "guest"), timeout=5)

        if response.status_code == 200:
            queue_info = response.json()
            total_messages = queue_info.get("messages", 0)

            if total_messages > 0:
                celery_logger.info(f"Verify Queue Task ({request_id}): process_queue has {total_messages} messages. Retrying in 5 seconds...")
                raise self.retry(countdown=5)

        celery_logger.info(f"Verify Queue Task ({request_id}): process_queue is empty. Starting verification.")
        # ... continue with verification
"""

if __name__ == "__main__":
    check_process_queue_length()
