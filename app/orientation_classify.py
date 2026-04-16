from paddleocr import DocImgOrientationClassification
import logging
from PIL import Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
_model_predict_orientation = DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori", cpu_threads=10, model_dir="/home/cntt/.paddlex/official_models/PP-LCNet_x1_0_doc_ori")

app = FastAPI(
    title="Orientation detection Service",
    description="Asynchronous Orientation detection ",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_orientation_predictor():
    global _model_predict_orientation
    if _model_predict_orientation is None:
        _model_predict_orientation = DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori", cpu_threads=10, model_dir="/home/cntt/.paddlex/official_models/PP-LCNet_x1_0_doc_ori")
    return _model_predict_orientation


def image_orientation_classification(image_path: str) -> str:
    img = Image.open(image_path)
    # logger.info(f"Classifying orientation for image: {image_path}")
    # global model_predict_orientation = DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori", model_dir="/home/cntt/.paddlex/official_models/PP-LCNet_x1_0_doc_ori")
    # model_predict_orientation = get_orientation_predictor()
    output = _model_predict_orientation.predict(image_path, batch_size=1)
    # logger.info(f"Orientation classification output: {output}")
    for res in output:
        # logger.info(f"Orientation label: {res.get('label_names')[0]}")
        if res.get("label_names")[0]== "90":
            rot_image = img.transpose(Image.ROTATE_90)
            rot_image.save(image_path)
        elif res.get("label_names")[0]== "180":
            rot_image = img.transpose(Image.ROTATE_180)
            rot_image.save(image_path)
        elif res.get("label_names")[0]== "270":      
            rot_image = img.transpose(Image.ROTATE_270)
            rot_image.save(image_path)     
    return res.get('label_names')[0]

@app.post("/classify_orientation/")
def classify_orientation_endpoint(image_path: str ):
    """
    Endpoint to classify the orientation of an image.
    """
    orientation = image_orientation_classification(image_path)
    return {"image_path": image_path, "orientation": orientation}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9091)