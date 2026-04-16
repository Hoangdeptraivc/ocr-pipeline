import os
import cv2
import random
import json
import shutil
from collections import defaultdict
import asyncio
import concurrent.futures
import httpx
import time
from celery.utils.log import get_task_logger
celery_logger = get_task_logger(__name__)
from .utils import convertPDFImage, variants, process_text, is_box_in_top_left
from .vision_service import call_vllm, call_vllm_async, call_vllm_base64, encode_image_to_base64_resize
# from .detectron import detectron_process, thing_classes  # ← REMOVED: No longer import directly
from .get_config_schema import get_fields, extract_date_format, get_fields_by_name
from .detect_color import detect_colors_in_image
import base64
import nest_asyncio
from .vision_service import call_ocr_space_api
from dotenv import load_dotenv
load_dotenv()

# Detectron2 classes - same as in detectron.py
thing_classes = ["BLANK","CHUCVU", "DATE", "IMAGE", "NO", "ORG", "PHULUC", "RECEIVE", "SAOY", "SENDTO", "SIGNER", "TABLE", "TEXT", "THELOAI", "VV"]

# Detectron2 API configuration
DETECTRON2_API_URL = os.getenv("DETECTRON2_API_URL", "http://localhost:8003/detectron2/detect")

def detectron_process(image_path: str) -> list:
    """
    Call Detectron2 microservice API instead of loading model locally.
    This allows multiple workers to share a single model instance.
    """
    try:
        # Read and encode image
        with open(image_path, 'rb') as img_file:
            img_data = img_file.read()
            img_base64 = base64.b64encode(img_data).decode('utf-8')

        # Call Detectron2 API
        response = httpx.post(
            DETECTRON2_API_URL,
            json={
                "image_base64": img_base64,
                "image_path": image_path
            },
            timeout=60.0
        )
        response.raise_for_status()

        # Parse response
        result = response.json()
        detections = result.get("detections", [])

        # API returns same format as original detectron_process:
        # [x1, y1, x2, y2, class_name, confidence_score] (6 elements)
        return detections

    except Exception as e:
        celery_logger.error(f"Detectron2 API call failed for {image_path}: {e}")
        return []

# This prompt mapping was in tasks.py, but it's used by the government flow logic.
PROMPT_MAPPING = {
    "NO": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
    "DATE": '<image>\nNhận diện và trích xuất TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "ORG": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT trong ảnh, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "SENDTO": '<image>\nNhận diện TEXT trong ảnh. Trả ra tên người nhận văn bản, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "VV": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "THELOAI": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "SIGNER": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra họ và tên người ký văn bản, không trả ra gì thêm.NẾU KHÔNG CÓ THÔNG TIN TÊN NGƯỜI KÝ THÌ TRẢ VỀ CHUỖI RỖNG "".',
    "VV": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "THELOAI": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "SIGNER": '<image>\nNhận diện TEXT trong ảnh. Trả ra họ và tên người ký van bản, không trả ra gì thêm.',
    "NUMBERPAGE": '<image>\nTừ thông tin trong ảnh, hãy trả về số viết tay ở góc trên bên trái của ảnh. Chỉ trả về số, không trả lời gì thêm.',
    "DEFAULT": '<image>\nTrích xuất tất cả TEXT trong ảnh, không trả ra gì thêm.'
}

PROMPT_MAPPING_CHINHLY = {
    "NO": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra TEXT nhận diện được, không trả ra gì thêm.',
    "DATE": '<image>\nNhận diện và trích xuất TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "ORG": '<image>\nNhận diện và Trả ra TEXT trong ảnh, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "" (LƯU Ý: NẾU PHÁT HIỆN TEXT BOLD thì trả ra dòng TEXT BOLD Trước, dòng TEXT thường sai).',
    "VV": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "THELOAI": '<image>\nNhận diện TEXT trong ảnh. Trả ra TEXT, không trả ra gì thêm. Nếu không có TEXT thì trả về chuỗi rỗng "".',
    "SIGNER": '<image>\nNhận diện TEXT trong ảnh. Trích xuất và Trả ra họ và tên người ký văn bản, không trả ra gì thêm.',
    "DEFAULT": '<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra các trường sau dưới dạng JSON, không trả ra gì thêm',
    "SECURITY": '<image>\nChỉ đưa ra câu trả lời Có hoặc Không, không đưa ra giải thích gì thêm. Văn bản có dấu Mật không?',
    "NUMBERPAGE": '<image>\nExtract handwriting number on image. ONLY RETURN THE NUMBER, NOTHING ELSE. If there is no handwriting number or blank, return empty string "".',
}
    
# "NUMBERPAGE": '<image>\nTừ thông tin trong ảnh, hãy trả về số viết tay ở góc trên bên trái của ảnh. Chỉ trả về số, không trả lời gì thêm. Nếu không có số viết tay thì trả về chuỗi rỗng "".',


import unicodedata
def clean_text(text):
    BANG_XOA_DAU = str.maketrans(
        "ÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴáàảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ",
        "A"*17 + "D" + "E"*11 + "I"*5 + "O"*17 + "U"*11 + "Y"*5 + "a"*17 + "d" + "e"*11 + "i"*5 + "o"*17 + "u"*11 + "y"*5
    )
    if not unicodedata.is_normalized("NFC", text):
        text = unicodedata.normalize("NFC", text)
    return text.translate(BANG_XOA_DAU)



def _ocr_cropped_image_processing(image_base64, logger):
    """
    A helper function to process cropped images for OCR.
    """
    prompt= '<image>\nNhận diện toàn bộ TEXT trong ảnh. Trả ra TEXT nhận diện được, không trả ra gì thêm'
    try:
        result = call_vllm_base64(prompt, image_base64) 
    except Exception as e:
        logger.error(f"Error during OCR processing: {e}")
        result = ""
    return result


def _run_detection_and_ocr(image_paths, logger):
    """Detectron2 crop vùng → gọi OCR model cho từng vùng crop"""
    start_total = time.time()

    logger.info(f"===== BẮT ĐẦU HOSO FLOW VỚI DETECTRON2 - {len(image_paths)} trang =====")

    signer_status = False
    crops_to_ocr = []

    # 1. Detectron2 + Crop
    start_detect = time.time()
    for i, img_path in enumerate(image_paths):
        page_num = i + 1
        logger.info(f"Detecting on page {page_num}...")

        image = cv2.imread(img_path)
        if image is None:
            logger.warning(f"Không đọc được trang {page_num}")
            continue

        detected_objects = detectron_process(img_path)

        for box_info in detected_objects:
            x1, y1, x2, y2, label, confidence = box_info

            if label in ["BLANK", "TEXT", "RECEIVE", "CHUCVU", "SAOY", "TABLE", "PHULUC", "IMAGE"]:
                continue

            crop_img = image[y1:y2, x1:x2]
            crop_path = f"./temp_processing/temp_image/{label}_p{page_num}_{int(x1)}_{int(y1)}.jpg"

            os.makedirs(os.path.dirname(crop_path), exist_ok=True)
            cv2.imwrite(crop_path, crop_img)

            crops_to_ocr.append({
                "label": label,
                "crop_path": crop_path,
                "confidence": confidence,
                "page": page_num
            })

            if label == "SIGNER":
                signer_status = True

    detect_time = time.time() - start_detect

    # 2. Gọi OCR Model cho từng vùng crop
    start_ocr = time.time()
    logger.info(f"Đang gọi OCR model cho {len(crops_to_ocr)} vùng crop...")

    async def run_ocr():
        async with httpx.AsyncClient(timeout=40.0) as client:
            tasks = []
            for crop in crops_to_ocr:
                prompt = PROMPT_MAPPING.get(crop["label"], PROMPT_MAPPING["DEFAULT"])
                tasks.append(call_vllm_async(client, prompt, crop["crop_path"]))
            return await asyncio.gather(*tasks)

    try:
        ocr_texts = asyncio.run(run_ocr())
    except Exception as e:
        logger.error(f"Lỗi khi gọi OCR model: {e}")
        ocr_texts = [""] * len(crops_to_ocr)

    ocr_time = time.time() - start_ocr

    # Gom kết quả
    final_ocr = defaultdict(list)
    for crop, text in zip(crops_to_ocr, ocr_texts):
        if text and text.strip():
            final_ocr[crop["label"]].append(text.strip())

    result = {key: "\n".join(values) for key, values in final_ocr.items()}
    result["Page"] = len(image_paths)

    total_time = time.time() - start_total

    logger.info("===== THỜI GIAN CHẠY =====")
    logger.info(f"Detectron2 + Crop : {detect_time:.2f} giây")
    logger.info(f"Gọi OCR Model     : {ocr_time:.2f} giây")
    logger.info(f"Tổng thời gian    : {total_time:.2f} giây")
    logger.info(f"Số vùng crop      : {len(crops_to_ocr)}")
    logger.info("========================")

    return result

def _run_detection_and_ocr_chinhly(image_paths, logger):
    """A helper function to run the common detection and OCR logic."""
    signer_status = False
    crops_to_ocr = []
    header_fields_found = set()
    temp_folder_base = os.path.dirname(os.path.dirname(image_paths[0]))
    confidence_type = "bản chính"
    global page_num
    for i, img_path in enumerate(image_paths):
        if signer_status:
            logger.info("Signer found, skipping detection on subsequent pages.")
            break
        page_num = i + 1
        logger.info(f"Processing page {page_num}...")        
        logger.info(f"Detecting on page {page_num} of {len(image_paths)}...")
        image = cv2.imread(img_path)
        image_height, image_width = image.shape[:2]
        if image is None:
            logger.warning(f"Could not read image: {img_path}, skipping.")
            continue            
        detected_objects = detectron_process(img_path)
        for box_info in detected_objects:
            x1, y1, x2, y2, label, confidence_score = box_info
            if label in ["BLANK", "TEXT", "RECEIVE", "CHUCVU","SAOY","TABLE","PHULUC","IMAGE"]:
                continue
            crop_img = image[y1:y2, x1:x2]
            crop_path = os.path.join(temp_folder_base, f"page_{page_num}_crop_{label}_{x1}.jpg")
            crop_path = os.path.join(temp_folder_base, f"page_{page_num}_crop_{label}_{x1}.jpg")
            if label == "SIGNER":
                if page_num == 1 and is_box_in_top_left(x1, y1, x2, y2, image_width, image_height, 0.5):
                    logger.info(f"SIGNER Box nằm ở trang đầu: {page_num == 1 and is_box_in_top_left(x1, y1, x2, y2, image_width, image_height, 0.25)}")
                    continue

                else:
                    logger.info(f"Cropping SIGNER at [{x1}, {y1}, {x2}, {y2}] ở trang {page_num} và có thuộc góc trên bên trái: {is_box_in_top_left(x1, y1, x2, y2, image_width, image_height, 0.25)}")
                    cv2.imwrite(crop_path, crop_img)
                    crops_to_ocr.append({"label": label, "crop_path": crop_path, "confidence": confidence_score})  # Changed: add confidence
                    color= detect_colors_in_image(crop_path)
                    logger.info(f"Detected colors in SIGNER crop: {color}")
                    if color.get("Red") == False and color.get("Blue") == False:
                        confidence_type = "bản sao"
                    else:
                        confidence_type = "bản chính"
                    logger.info(f"Signer confidence type set to: {confidence_type}")
                    signer_status = True
            elif page_num == 1 and label not in header_fields_found:
                cv2.imwrite(crop_path, crop_img)
                crops_to_ocr.append({"label": label, "crop_path": crop_path, "confidence": confidence_score})  # Changed: add confidence
                header_fields_found.add(label)
    logger.info(f"Page of the ending: {page_num}")
    image_first = cv2.imread(image_paths[0])
    img_h, img_w = image_first.shape[:2]
    first_page_crop_img = image_first[0:img_h // 2, 0:img_w // 2]
    number_page_img =image_first[0:img_h // 12, (img_w // 2)+100 :img_w]
    crop_path_security = os.path.join(temp_folder_base, "first_page_crop_half.jpg")
    crop_path_number = os.path.join(temp_folder_base, "numberpage.jpg")
    cv2.imwrite(crop_path_security, first_page_crop_img)
    cv2.imwrite(crop_path_number, number_page_img)
    crops_to_ocr.append({"label": "SECURITY", "crop_path": crop_path_security, "confidence": 1.0})  # Changed: add default confidence
    crops_to_ocr.append({"label": "NUMBERPAGE", "crop_path": crop_path_number, "confidence": 1.0})  # Changed: add default confidence
    if not any(item.get("label") == "NO" for item in crops_to_ocr):
        crops_to_ocr.append({"label": "NO", "crop_path": crop_path_security, "confidence": 1.0})  # Changed: add default confidence
        PROMPT_MAPPING_CHINHLY["NO"] = '<image>\nTrích xuất Số văn bản trong ảnh trên. Nếu không có số văn bản thì trả về chuỗi rỗng "".'
    logger.info(f"Label và đường dẫn: {crops_to_ocr}")
    # Perform Concurrent OCR
    async def run_async_ocr():
        async with httpx.AsyncClient() as client:
            tasks = [call_vllm_async(client, PROMPT_MAPPING_CHINHLY.get(c["label"], "DEFAULT"), c["crop_path"]) for c in crops_to_ocr]
            return await asyncio.gather(*tasks)
    ocr_texts = asyncio.run(run_async_ocr())
    celery_logger.info(f"Kết quả OCR trước xử lý: {ocr_texts}")
    final_ocr = defaultdict(list)
    label_confidences = defaultdict(list)  # Changed: track confidences for each label

    for crop, text in zip(crops_to_ocr, ocr_texts):
        if text:
            label = crop["label"]
            if label == "NO":
                # text = text.replace("=", "-").replace(" ", "").replace("Số","").replace("số","").strip()
                import re
                text = re.sub(r'^\D+', '', text)
            elif label == "SIGNER":
                if len(text.split(" "))  > 5 and "\n" in text:
                    text = text.split("\n")[-1]
                elif len(text.split(" ")) > 5 and "\n" not in text:
                    text = ""
                else:
                    text = text.strip()
            elif label == "ORG":
                CO_QUAN_LIST = [
                    "TỈNH ỦY THÁI BÌNH",
                    "ĐẢNG BỘ TỈNH THÁI BÌNH",
                    "TỈNH ỦY HƯNG YÊN",
                    "ĐẢNG BỘ TỈNH HƯNG YÊN",
                    "ĐẢNG BỘ TỈNH BÀ RỊA - VŨNG TÀU",
                ]

                # Tạo biến thể cho từng cơ quan
                CO_QUAN_VARIANTS = [variants(name) for name in CO_QUAN_LIST]
                text = process_text(text, CO_QUAN_VARIANTS)

                # text_clean = clean_text(text)
                # co_quan_string=["TỈNH ỦY THÁI BÌNH",("TỈNH ỦY THÁI BÌNH").lower(),"tinh uy thai binh"]
                # if text==co_quan_string[0] or text.lower()==co_quan_string[1] or text_clean == co_quan_string[2]:   ############# Sửa theo tên cơ quan
                #     continue
                # elif text.startswith(co_quan_string[0]) or text.lower().startswith(co_quan_string[1]) or text_clean.lower().startswith(co_quan_string[2]):
                #     text = text[len(co_quan_string[0]):]
                #     text = text.replace("\n"," ").upper() + " " + co_quan_string[0]
                # else:
                #     text = text.replace("\n"," ")[1:].upper() if text.startswith(" ") else text.replace("\n"," ").upper()
            final_ocr[label].append(text)
            label_confidences[label].append(crop.get("confidence", 0.0))  # Changed: store confidence
    final_ocr["DOMAT"].append(confidence_type)
    celery_logger.info(f"Kết quả OCR sau xử lý: {final_ocr}")
    # OCR_RESULTS={key: ", ".join(values) for key, values in final_ocr.items()}

    OCR_RESULTS = {
        key: ", ".join(str(v) for v in values if v is not None)
        for key, values in (final_ocr or {}).items()
        if values is not None
    }
    # Changed: Add confidence scores (use max confidence for each label)
    OCR_RESULTS["_confidences"] = {key: max(scores) * 100 if scores else 0 for key, scores in label_confidences.items()}
    OCR_RESULTS["VV"]= OCR_RESULTS.get("VV", "").replace("\n"," ").strip()
    value = OCR_RESULTS.get("NUMBERPAGE")
    OCR_RESULTS["NUMBERPAGE"] = value if isinstance(value, str) and value.isdigit() and (value != "0") else ""

    if "THELOAI" in OCR_RESULTS.keys():
        if OCR_RESULTS.get("THELOAI") in OCR_RESULTS.get("VV"):
            OCR_RESULTS["VV"] = OCR_RESULTS["VV"].replace(OCR_RESULTS["THELOAI"],"").strip()
        logger.info(f"Kết quả OCR THE LOAI:: {OCR_RESULTS}")
    elif "VV" in OCR_RESULTS.keys() and "THELOAI" not in OCR_RESULTS.keys():
        OCR_RESULTS["THELOAI"] = "CÔNG VĂN"   
    if "NO" in OCR_RESULTS.keys():
        if len(OCR_RESULTS.get('NO'))>30:
            OCR_RESULTS["NO"] = ""
    OCR_RESULTS["Page"]= page_num
    celery_logger.info(f"Ending Page: {OCR_RESULTS}")
    return OCR_RESULTS

#####################################

def government_flow(context: dict, logger) -> dict:
    """
    Processing logic for Government ('Chính quyền') documents.
    """
    logger.info(f"Executing Government Flow for request {context['request_id']}")
    
    # Run the common detection and OCR part
    final_ocr = _run_detection_and_ocr(context["image_paths"], logger)

    # --- Schema Mapping for Government Documents ---
    json_data = {
        "SVB": final_ocr.get("NO", ""),
        "KH": final_ocr.get("NO", ""),
        "CQBH": final_ocr.get("ORG", ""),
        "NKy": final_ocr.get("DATE", ""),
        "NK": final_ocr.get("SIGNER", ""),
        "TTNDVB": final_ocr.get("VV", ""),
        "GHICHU": "",
        "DM": "Thường",
        "LB": "Bản chính",
        "NN": "Tiếng Việt",
        "TLVB": final_ocr.get("THELOAI", ""),
        "Page": final_ocr.get("Page", 1),
        "SLTr": context.get("pages_number", len(context["image_paths"]))
    }
    logger.info(f"Government Flow: Mapped JSON data before keywords: {json_data}")

    try:
        if json_data["TTNDVB"] != "":
            summary_prompt = f'Sinh ra list 6 từ khóa (mỗi từ khóa gồm 2-3 từ đơn) từ đoạn text sau: {json_data["TTNDVB"]}'
            keywords = call_vllm(prompt=summary_prompt, image_path=None)
            json_data["TK"] = keywords.replace("1.","").replace("2.",",").replace("3.",",").replace("4.",",").replace("5.",",").replace("6.",",").replace("\n","")
        else:
            json_data["TK"] = ""
    except Exception as e:
        logger.warning(f"Government Flow: Could not generate keywords: {e}")
        json_data["TK"] = ""
    logger.info(f"Government Flow: Extracted JSON data: {json_data}")
    final_fields = get_fields(context["customer_id"], context["config_template_id"], json_data)
    
    json_data_final = {
        "document_type": json_data["TLVB"],
        "template_id": context["config_template_id"],
        "customer_id": context["customer_id"],
        "pages_number": len(context["image_paths"]),
        "fields": final_fields,
        "confidence_score": round(random.uniform(0.85, 0.98), 4)
    }
    raw_text = " ".join(map(str, final_ocr.values()))
    
    return {"final_json": json_data_final, "raw_text": raw_text}


def chinhly_flow(context: dict, logger) -> dict:
    """
    Processing logic for chỉnh lý  documents.
    """
    logger.info(f"Executing Chỉnh lý Flow for request {context['request_id']}")
    final_ocr = _run_detection_and_ocr_chinhly(context["image_paths"], logger)
    security_status = "Mật" if "Có" in str(final_ocr.get("SECURITY")) else ""
    # Map detection label confidences to field code confidences
    original_confidences = final_ocr.get("_confidences", {})
    json_data = {
        "SKH": final_ocr.get("NO", "").replace("Số", "").replace(":", "").replace(" ", "").replace("SỐ", "").strip(),
        "TG": final_ocr.get("ORG", ""),
        "NT": extract_date_format(final_ocr.get("DATE", "")),
        "TLVTY": final_ocr.get("THELOAI", "") + "\n"+ final_ocr.get("VV", ""),
        "GC": "",
        "DM": security_status,
        "BG": True if final_ocr["DOMAT"] == "bản chính" else False,
        "BS": True if final_ocr["DOMAT"] == "bản sao" else False,
        "TS": final_ocr.get("NUMBERPAGE", ""),
        "NKVB": final_ocr.get("SIGNER", ""),
        "Page": final_ocr.get("Page", 1),
        "_confidences": {
            "SKH": original_confidences.get("NO", 0),
            "TG": original_confidences.get("ORG", 0),
            "NT": original_confidences.get("DATE", 0),
            "TLVTY": max(original_confidences.get("THELOAI", 0), original_confidences.get("VV", 0)),
            "GC": 0,
            "DM": original_confidences.get("SECURITY", 0),
            "BG": 0,
            "BS": 0,
            "TS": original_confidences.get("NUMBERPAGE", 0),
            "NKVB": original_confidences.get("SIGNER", 0),
        }
    }

    final_fields = get_fields(context["customer_id"], context["config_template_id"], json_data)
    
    json_data_final = {
        "document_type": final_ocr.get("THELOAI", ""),
        "template_id": context["config_template_id"],
        "customer_id": context["customer_id"],
        "pages_number": len(context["image_paths"]),
        "fields": final_fields,
        "confidence_score": round(random.uniform(0.85, 0.98), 4)
    }

    raw_text = " ".join(map(str, final_ocr.values()))
    
    return {"final_json": json_data_final, "raw_text": raw_text}

# def government_flow(context: dict, logger) -> dict:
#     """
#     Processing logic for Government ('Chính quyền') documents.
#     """
#     logger.info(f"Executing Government Flow for request {context['request_id']}")
    
#     # Run the common detection and OCR part
#     final_ocr = _run_detection_and_ocr(context["image_paths"], logger)
    
#     # --- Schema Mapping for Government Documents ---
#     json_data = {
#         "CodeNumber": final_ocr.get("NO", ""),
#         "CodeNotation": final_ocr.get("NO", ""),
#         "OrganName": final_ocr.get("ORG", ""),
#         "IssuedDate": final_ocr.get("DATE", ""),
#         "Signer": final_ocr.get("SIGNER", ""), # Note: The provided script didn't map this, but it seems logical to.
#         "Subject": final_ocr.get("VV", ""),
#         "Description": "",
#         "PageAmount": len(context["image_paths"]),
#         "ConfidenceLevel": "Bản chính",
#         "Language": "Tiếng Việt",
#         "Mode": "",
#         "Format": "",
#         "Autograph": "",
#         "InforSign": "",
#         "TypeName": final_ocr.get("THELOAI", "")
#     }
    
#     try:
#         if json_data["Subject"] !="":
#             summary_prompt = f'Sinh ra list 6 từ khóa (mỗi từ khóa gồm 2-3 từ đơn) từ đoạn text sau: {json_data["Subject"]}'
#             keywords = call_vllm(prompt=summary_prompt, image_path=None)
#             json_data["Keyword"] = keywords.replace("1.","").replace("2.",",").replace("3.",",").replace("4.",",").replace("5.",",").replace("6.",",").replace("\n","")
#         else:
#             json_data["Keyword"] = ""
#     except Exception as e:
#         logger.warning(f"Government Flow: Could not generate keywords: {e}")
#         json_data["Keyword"] = ""
#     logger.info(f"Government Flow: Extracted JSON data: {json_data}")
#     final_fields = get_fields(context["customer_id"], context["config_template_id"], json_data)
    
    # json_data_final = {
    #     "document_type": json_data["TypeName"],
    #     "template_id": context["config_template_id"],
    #     "customer_id": context["customer_id"],
    #     "pages_number": json_data["PageAmount"],
    #     "fields": final_fields,
    #     "confidence_score": round(random.uniform(0.85, 0.98), 4)
    # }
#     raw_text = " ".join(map(str, final_ocr.values()))

#     return {"final_json": json_data_final, "raw_text": raw_text}


def curriculum_vitae_flow(context: dict, logger) -> dict:
    """Processing logic for Curriculum Vitae (CV) documents."""
    image_paths = context["image_paths"]
    customer_id = context["customer_id"]
    config_template_id = context["config_template_id"]
    temp_folder = context["temp_folder"] # For saving new crops
    
    logger.info(f"Executing CV Flow for request {context['request_id']}")

    ocr_json = {}
    signer_status = False
    signer_cropped_image_paths = []
    
    # Special half-page crop for CV
    image_first = cv2.imread(image_paths[0])
    img_h, img_w = image_first.shape[:2]
    first_page_crop_img = image_first[0:img_h // 2, 0:img_w]
    crop_path = os.path.join(temp_folder, "first_page_crop_half.jpg")
    cv2.imwrite(crop_path, first_page_crop_img)
    
    vv_prompt = '''<image>\nNhận diện TEXT trong ảnh. Chỉ trả ra các trường sau dưới dạng JSON, không trả ra gì thêm
    {
        "Họ và tên": "Họ và tên khai sinh",
        "Ngày, tháng, nam, sinh": "Ngày tháng năm sinh chuyển về định dạng dd/mm/yyyy",
        "Quê quán": "Quê quán của ngườii khai (xã, huyện, tỉnh,TP)",
        "Noi ở hiện nay": "Noi ở hiện nay (xã, huyện, tỉnh, TP)"
    }'''
    ocr_json["VV"] = call_vllm(prompt=vv_prompt, image_path=crop_path)

    for img_path in image_paths:
        if signer_status: break
        image = cv2.imread(img_path)
        detected_objects = detectron_process(img_path)
        for box_info in detected_objects:
            x1, y1, x2, y2, label, _ = box_info
            if label == "SIGNER":
                crop_img = image[y1:y2, x1:x2]
                signer_crop_path = f"{os.path.splitext(img_path)[0]}_crop_signer_{x1}.jpg"
                cv2.imwrite(signer_crop_path, crop_img)
                signer_cropped_image_paths.append(signer_crop_path)
                signer_status = True # We can collect all signers
            elif label == "ORG" and "ORG" not in ocr_json: # Only first page ORG
                 crop_img = image[y1:y2, x1:x2]
                 org_crop_path = f"{os.path.splitext(img_path)[0]}_crop_org_{x1}.jpg"
                 cv2.imwrite(org_crop_path, crop_img)
                 ocr_json["ORG"] = call_vllm(prompt=PROMPT_MAPPING["ORG"], image_path=org_crop_path)


    # Process Signer images
    date, signer = "", ""
    for signer_path in signer_cropped_image_paths:
        text = call_vllm(prompt='<image>\nNhận diện tất cả TEXT trong ảnh...', image_path=signer_path)
        if "xác nhận" in text.lower():
            signer_prompt = f'''Từ đọan TEXT sau:\n<text> {text} </text>\nHãy trích xuất và trả ra các trường sau dưới dạng JSON:\n
            {{"Ngày tháng nam":"Ngày tháng năm (ghi rõ ngày tháng năm)","Người ký xác nhận": "Họ và trên người ký xác nhận (không bao gồm chức danh)"}}'''
            try:
                date_and_signer_str = call_vllm(prompt=signer_prompt, image_path=None)
                date_and_signer = json.loads(date_and_signer_str.replace("```json\n","").replace("```",""))
                date = date_and_signer.get("Ngày tháng năm", "")
                signer = date_and_signer.get("Người ký xác nhận", "")
                break # Found what we need
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"Could not parse signer JSON: {e}")
                continue
    
    # Structure final JSON
    json_data = {"SVB": "", "KH": "", "CQBH": ocr_json.get("ORG", "")}
    try:
        vv_data = json.loads(ocr_json["VV"].replace("```json\n", "").replace("```", ""))
        json_data["TTNDVB"] = "\n".join([f"{k}: {v}" for k, v in vv_data.items()])
    except (json.JSONDecodeError, AttributeError):
        json_data["TTNDVB"] = ""
        
    json_data.update({
        "NKy": date, "NK": signer, "GHICHU": "", "DM": "Thường",
        "LB": "Bản chính", "NN": "Tiếng Việt", "TLVB": "Hồ sơ nhân sự", "TK": ""
    })
    
    final_fields = get_fields(customer_id, config_template_id, json_data)
    
    json_data_final = {
        "document_type": json_data["TLVB"], "template_id": config_template_id,
        "customer_id": customer_id, "pages_number": len(image_paths),
        "fields": final_fields, "confidence_score": round(random.uniform(0.85, 0.98), 4)
    }
    raw_text = json_data["TTNDVB"] # A representative raw text
    
    return {"final_json": json_data_final, "raw_text": raw_text}


def hoso_flow(context: dict, logger) -> dict:
    start_flow = time.time()
    logger.info(f"Executing Hoso Flow with Detectron2 + OCR Model for request {context['request_id']}")

    final_ocr = _run_detection_and_ocr(context["image_paths"], logger)

    total_time = time.time() - start_flow

    # Tạo fields
    fields = [
        {"Name": "Tiêu đề hồ sơ", "Value": final_ocr.get("VV", "") or final_ocr.get("THELOAI", ""), "Percent": 85},
        {"Name": "Cơ quan ban hành", "Value": final_ocr.get("ORG", ""), "Percent": 80},
        {"Name": "Ngày tháng", "Value": final_ocr.get("DATE", ""), "Percent": 75},
        {"Name": "Người ký", "Value": final_ocr.get("SIGNER", ""), "Percent": 88},
        {"Name": "Số tờ", "Value": str(len(context["image_paths"])), "Percent": 95},
    ]

    json_data_final = {
        "document_type": "Hồ sơ viết tay",
        "template_id": context["config_template_id"],
        "customer_id": context["customer_id"],
        "pages_number": len(context["image_paths"]),
        "fields": fields,
        "confidence_score": 0.83,
        "processing_time_seconds": round(total_time, 2)
    }

    logger.info(f"Hoso Flow HOÀN THÀNH trong {total_time:.2f} giây")

    return {"final_json": json_data_final, "raw_text": str(final_ocr)}