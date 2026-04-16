from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List
import uvicorn
import json
from datetime import datetime
import logging

# Thiết lập logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Webhook Receiver", 
              description="Server nhận webhook callback từ OCR service")

# Lưu trữ các webhook đã nhận để kiểm tra
received_webhooks: List[Dict[str, Any]] = []

@app.post("/webhook/ocr-results")
async def receive_webhook(request: Request):
    """
    Endpoint nhận webhook callback từ OCR service
    """
    try:
        # Lấy dữ liệu webhook
        webhook_data = await request.json()
        
        # Ghi log
        logger.info(f"Received webhook: Request ID {webhook_data.get('request_id', 'unknown')}")
        
        # Thêm thông tin thời gian nhận
        webhook_data["received_at"] = datetime.now().isoformat()
        
        # Lưu webhook để xem sau
        received_webhooks.append(webhook_data)
        
        # In nội dung webhook ra console để dễ theo dõi
        logger.info(f"Webhook content: {json.dumps(webhook_data, indent=2, ensure_ascii=False)}")
        
        # Trả về thành công
        return {"status": "success", "message": "Webhook received successfully"}
        
    except Exception as e:
        logger.error(f"Error processing webhook: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process webhook: {str(e)}")

@app.get("/webhooks")
async def list_webhooks():
    """
    Endpoint để xem tất cả webhook đã nhận
    """
    return {"count": len(received_webhooks), "webhooks": received_webhooks}

@app.get("/webhooks/{request_id}")
async def get_webhook(request_id: str):
    """
    Tìm webhook theo request_id
    """
    for webhook in received_webhooks:
        if webhook.get("request_id") == request_id:
            return webhook
    
    raise HTTPException(status_code=404, detail=f"No webhook found for request ID: {request_id}")

@app.get("/health")
async def health_check():
    """
    Kiểm tra sức khỏe API
    """
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "webhooks_received": len(received_webhooks)
    }

if __name__ == "__main__":
    # Chạy server trên cổng khác để không xung đột với OCR service
    uvicorn.run("webhook_ocr:app", host="0.0.0.0", port=9092, reload=True)