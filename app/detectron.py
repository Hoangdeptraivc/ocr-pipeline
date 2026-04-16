import os
import cv2
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo
from detectron2.data import MetadataCatalog

from dotenv import load_dotenv
load_dotenv()

# --- Global Cache for the Predictor ---
# We initialize it to None. It will be created on the first use inside a worker process.
_predictor = None

# --- Configuration is defined globally, which is fine ---
# thing_classes = ["BLANK","CHUCVU", "DATE", "NO", "ORG", "PHULUC", "RECEIVE", "SENDTO", "SIGNER", "TEXT", "THELOAI", "VV"]
thing_classes =["BLANK","CHUCVU", "DATE", "IMAGE", "NO", "ORG", "PHULUC", "RECEIVE", "SAOY", "SENDTO", "SIGNER", "TABLE", "TEXT", "THELOAI", "VV"]
# print(len(thing_classes))
# MetadataCatalog.get("custom_test").set(thing_classes=thing_classes)
# custom_metadata = MetadataCatalog.get("custom_test")

def get_detectron_predictor():
    """
    Initializes and returns a singleton Detectron2 predictor instance.
    This function ensures the model is loaded only once per worker process.
    """
    global _predictor
    # This is the key: check if the predictor has been initialized in this process.
    if _predictor is None:
        print("--- Initializing Detectron2 predictor for this worker process... ---")
        
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        
        # weights_path = os.getenv("DETECTRON_WEIGHTS")
        # if not weights_path or not os.path.exists(weights_path):

        #     raise FileNotFoundError(f"Detectron weights not found at path: {weights_path}")
            
        # cfg.MODEL.WEIGHTS = weights_path
        cfg.MODEL.WEIGHTS = "../detectron_weights/model_final.pth"
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(thing_classes)
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.8
        cfg.MODEL.DEVICE = "cuda"  # Let Detectron2 handle the device mapping

        # Create the predictor object and cache it in the global variable
        _predictor = DefaultPredictor(cfg)
        
        # This setup only needs to be done once alongside the predictor
        MetadataCatalog.get("custom_metadata").set(thing_classes=thing_classes)
        custom_metadata = MetadataCatalog.get("custom_metadata")
        # MetadataCatalog.get("custom_metadata").set(thing_classes=thing_classes)
        # print("--- Detectron2 predictor initialized. ---")

    return _predictor

def detectron_process(image_path: str) -> list:
    """
    Processes an image using the lazily-initialized Detectron2 predictor.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"[Skipped] Cannot read image: {image_path}")
        return []

    # Get the predictor. This will initialize it on the first call in this process.
    predictor = get_detectron_predictor()

    outputs = predictor(img)
    
    instances = outputs["instances"]
    result = []
    for box, label, confidence_score in zip(instances.pred_boxes.tensor.cpu().numpy(), instances.pred_classes.cpu().numpy(), instances.scores.cpu().numpy()):
        x1, y1, x2, y2 = box
        # Use the globally registered metadata
        class_name = MetadataCatalog.get("custom_metadata").thing_classes[label]
        result.append([int(x1), int(y1), int(x2), int(y2), class_name, float(confidence_score)])
        
    return result


if __name__ == "__main__":
    # For local testing
    test_image_path = "../temp_processing/2a752233-baed-4bed-8ccf-4f0318e3c08d/pages/page_1.jpg"  # Replace with your test image path
    detections = detectron_process(test_image_path)
    for det in detections:
        print(det)