from fastapi import FastAPI, UploadFile, File, HTTPException
# Note: detectron_process is defined below in this file, not imported
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo
from detectron2.data import MetadataCatalog
from pydantic import BaseModel, Field
import os
import cv2
import base64
import numpy as np
_predictor = None

class ImageDetect(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded image data")
    image_path: str = Field(..., description="Path to the image file")

app=FastAPI()
thing_classes =["BLANK","CHUCVU", "DATE", "IMAGE", "NO", "ORG", "PHULUC", "RECEIVE", "SAOY", "SENDTO", "SIGNER", "TABLE", "TEXT", "THELOAI", "VV"]
def get_detectron_predictor():
    """
    Initializes and returns a singleton Detectron2 predictor instance.
    This function ensures the model is loaded only once per worker process.
    """
    global _predictor
    if _predictor is None:
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        cfg.MODEL.WEIGHTS = "../detectron_weights/model_final.pth"
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(thing_classes)
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.8
        cfg.MODEL.DEVICE = "cuda" 
        _predictor = DefaultPredictor(cfg)
        MetadataCatalog.get("custom_metadata").set(thing_classes=thing_classes)
        custom_metadata = MetadataCatalog.get("custom_metadata")
    return _predictor


@app.on_event("startup")
async def startup_event():
    print("🚀 Loading Detectron2 model on startup...")
    predictor = get_detectron_predictor()
    print("✅ Model loaded and ready!")
    dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
    _ = predictor(dummy_img)  # Chạy inference thử
    print("✅ Model warmed up and ready for predictions!")

    # (Tùy chọn) Chạy thêm vài lần để GPU ổn định
    for i in range(3):
        _ = predictor(dummy_img)
    print(f"✅ Model fully optimized and cached (warm-up completed)")


@app.on_event("shutdown")
async def shutdown_event():
    """Giải phóng model khi tắt app"""
    global _predictor
    print("🛑 Shutting down, cleaning up model...")
    if _predictor is not None:
        # Giải phóng GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _predictor = None
        print("✅ Model released from memory")
    print("👋 Server shutdown complete")

def detectron_process(image_base64, image_path) -> list:
    """
    Processes an image using the lazily-initialized Detectron2 predictor.
    MUST match the original detectron.py logic exactly!
    """
    # Decode image from base64
    img_binary = base64.b64decode(image_base64)
    nparr = np.frombuffer(img_binary, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        print(f"[Skipped] Cannot decode image from base64")
        return []

    # Get predictor (singleton)
    predictor = get_detectron_predictor()

    # Run inference
    outputs = predictor(img)
    instances = outputs["instances"]

    # Build result list - EXACTLY like detectron.py original
    result = []
    for box, label, confidence_score in zip(
        instances.pred_boxes.tensor.cpu().numpy(),
        instances.pred_classes.cpu().numpy(),
        instances.scores.cpu().numpy()
    ):
        x1, y1, x2, y2 = box
        class_name = MetadataCatalog.get("custom_metadata").thing_classes[label]
        # Return format: [x1, y1, x2, y2, class_name, confidence_score]
        # NO extra labels like "MAIN/COPY", "NUMBERPAGE", "SECURITY" (those are handled in flows.py)
        result.append([int(x1), int(y1), int(x2), int(y2), class_name, float(confidence_score)])

    return result



@app.post("/detectron2/detect")
def detect_image(input: ImageDetect):
    try:
        detections = detectron_process(image_base64=input.image_base64, image_path=input.image_path)
        return {"detections": detections}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)