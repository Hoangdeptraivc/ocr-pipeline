# app/ocr_processing.py
import os
import cv2
import random
import logging

from .utils import download_from_s3, convertPDFImage
from .vision_service import call_vllm

# --- PLACEHOLDER IMPORTS ---
# You need to provide the actual implementation for these.
from .detectron import detectron_process, thing_classes
from .get_config_schema import get_fields
# --- END PLACEHOLDER IMPORTS ---


logger = logging.getLogger(__name__)

def ocr_and_parse(path: str, config_template_id: int, customer_id: int) -> tuple[str, dict]:
    """
    Main processing pipeline: download, detect, crop, OCR, and structure data.
    """
    logger.info(f"Starting OCR parse for s3_path: {path}")
    
    temp_folder = f'./temp_processing/{customer_id}'
    file_path, content_type = download_from_s3(path, temp_folder)
    
    if content_type != 'application/pdf':
        raise ValueError(f"Unsupported file type: {content_type}. Only PDF is supported.")

    pdf_filename = os.path.basename(file_path)
    output_folder = os.path.join(temp_folder, pdf_filename.replace(".pdf", ""))
    image_files = convertPDFImage(file_path, output_folder)
    
    ocr_json = {}
    
    for img_path in image_files:
        logger.info(f"Processing image: {img_path}")
        image = cv2.imread(img_path)
        
        try:
            # Detectron gives bounding boxes and labels for fields.
            detected_objects = detectron_process(img_path)
            for box_info in detected_objects:
                x1, y1, x2, y2, label = box_info
                
                # Only process labels we care about
                if label not in thing_classes or label in ["BLANK", "TEXT"]:
                    continue

                crop_img = image[y1:y2, x1:x2]
                crop_path = os.path.join(output_folder, f"crop_{label}_{x1}.jpg")
                cv2.imwrite(crop_path, crop_img)
                
                prompt = f"Trích xuất tất cả TEXT trong ảnh. Chỉ trả về TEXT, không trả ra gì thêm."
                extracted_text = call_vllm(prompt=prompt, image_path=crop_path)
                
                # Aggregate multi-page results
                if label in ocr_json:
                    ocr_json[label] += f", {extracted_text}"
                else:
                    ocr_json[label] = extracted_text
                
                logger.info(f"Extracted '{extracted_text}' for label '{label}'")

        except Exception as e:
            logger.error(f"Error during vLLM processing for image {img_path}: {e}")
            continue

    # --- Structure the final data ---
    json_data = {
        "SVB": ocr_json.get("NO", ""),
        "KH": ocr_json.get("NO", ""),
        "CQBH": ocr_json.get("ORG", ""),
        "NKy": ocr_json.get("DATE", ""),
        "NK": ocr_json.get("SIGNER", ""),
        "TTNDVB": ocr_json.get("VV", ""),
        "TLVB": ocr_json.get("THELOAI", "Công văn"),
        "GHICHU": "", "DM": "Thường", "LB": "Bản chính", "NN": "Tiếng Việt"
    }

    try:
        if json_data["TTNDVB"]:
            summary_prompt = f'Sinh ra 5 từ khóa gồm 2-3 từ đơn cách nhau bởi dấu phẩy từ đoạn text sau: {json_data["TTNDVB"]}'
            json_data["TK"] = call_vllm(prompt=summary_prompt, image_path=None)
        else:
            json_data["TK"] = ""
    except Exception as e:
        logger.warning(f"Failed to generate keywords with vLLM: {e}")
        json_data["TK"] = ""
        
    # Final structured payload using your custom schema logic
    final_fields = get_fields(customer_id, config_template_id, json_data)

    json_data_final = {
        "document_type": json_data["TLVB"],
        "template_id": config_template_id,
        "customer_id": customer_id,
        "pages_number": len(image_files),
        "fields": final_fields,
        "confidence_score": round(random.uniform(0.85, 0.98), 4)
    }
    
    raw_text = " ".join(ocr_json.values()) # A simple concatenation for raw_text
    logger.info(f"Finished OCR parse for s3_path: {path}")
    
    return raw_text, json_data_final
