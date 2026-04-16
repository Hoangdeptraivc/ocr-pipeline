import base64
import logging
import os
import json
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import datetime
import httpx
import requests
from PIL import Image
import io
import re
from pdf2image import convert_from_bytes
from fastapi import FastAPI, UploadFile, HTTPException
import concurrent.futures
import asyncio
# Configure logger
logger = logging.getLogger(__name__)

# ================= OCR.SPACE CONFIGURATION =================
OCR_SPACE_API_URL = "https://api.ocr.space/parse/image"
OCR_SPACE_API_KEY = os.getenv("OCR_SPACE_API_KEY", "K87525526988957")
# ===========================================================

# ================= OLLAMA FOR TEXT ONLY (Profile Name) =================
OLLAMA_TEXT_API_URL = "http://172.16.30.69:11434/api/generate"
OLLAMA_TEXT_MODEL = "qwen3:8b"


# ========================================================================

# ================= IMAGE PROCESSING FUNCTIONS =================
def resize_image(image_path: str, ratio: int) -> bytes:
    """Resize image and return bytes."""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            new_size = (width // ratio, height // ratio)
            resized_img = img.resize(new_size, Image.LANCZOS)
            buffer = io.BytesIO()
            resized_img.save(buffer, format="JPEG")
            return buffer.getvalue()
    except IOError as e:
        logger.error(f"Error resizing image {image_path}: {e}")
        raise


def encode_image_to_base64_resize(image_path: str, resize_ratio) -> str:
    """Resize image and encode to base64."""
    try:
        image_bytes = resize_image(image_path, ratio=resize_ratio)
        return base64.b64encode(image_bytes).decode("utf-8")
    except IOError as e:
        logger.error(f"Error processing image {image_path}: {e}")
        raise


def encode_image_to_base64(image_path: str) -> str:
    """Encode image to base64 without resizing."""
    try:
        image_bytes = resize_image(image_path, ratio=1)
        return base64.b64encode(image_bytes).decode("utf-8")
    except IOError as e:
        logger.error(f"Error processing image {image_path}: {e}")
        raise


# =============================================================

# ================= OCR.SPACE API CALLS =================
def call_ocr_space_api(image_path: str) -> str:
    """Call OCR.space API to extract text from image."""
    try:
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

        payload = {
            'apikey': OCR_SPACE_API_KEY,
            'base64Image': f'data:image/jpg;base64,{encoded_string}',
            'language': 'vnm',
            'OCREngine': 2,
            'isOverlayRequired': False,
            'scale': True,
            'detectOrientation': True
        }

        response = requests.post(OCR_SPACE_API_URL, data=payload, timeout=30)
        result = response.json()

        if result.get('IsErroredOnProcessing', True):
            error_msg = result.get('ErrorMessage', ['Unknown error'])[0]
            logger.error(f"OCR.space error: {error_msg}")
            return ""

        if result['ParsedResults'] and len(result['ParsedResults']) > 0:
            return result['ParsedResults'][0]['ParsedText']
        return ""

    except Exception as e:
        logger.error(f"OCR.space call failed for {image_path}: {e}")
        return ""


async def call_ocr_space_async(image_path: str) -> str:
    """Async wrapper for OCR.space API."""
    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor() as pool:
        result = await loop.run_in_executor(pool, call_ocr_space_api, image_path)
    return result


# =======================================================

# ================= MAIN OCR FUNCTION (REPLACES VLLM) =================
async def call_vllm_async(client: httpx.AsyncClient, prompt: str, image_path: str) -> str:
    """
    Main OCR function using OCR.space.
    Note: prompt is ignored because OCR.space only does text extraction.
    """
    result = await call_ocr_space_async(image_path)
    return result


# ======================================================================

# ================= LEGACY FUNCTIONS (KEPT FOR COMPATIBILITY) =================
def call_vllm(prompt: str, image_path: Optional[str] = None) -> str:
    """Legacy sync function - uses OCR.space."""
    if image_path:
        return call_ocr_space_api(image_path)
    return ""


def call_vllm_base64(prompt: str, image_base64: Optional[str] = None) -> str:
    """Legacy function - not used anymore."""
    logger.warning("call_vllm_base64 is deprecated and not implemented.")
    return ""


# =============================================================================

# ================= PROFILE NAME FUNCTION (USES OLLAMA TEXT) =================
def call_llm_for_profile_name(info: str) -> str:
    """Call external Ollama to generate profile name (text only)."""
    organization_name_2 = os.getenv("ORG_NAME_4")
    prompt = f"""
    Thông tin:
    <info>
    {info}         
    </info>
    Yêu cầu:
    Hãy sử dụng thông tin đã cho ở trên đây đặt tên cho bộ hồ sơ chứa các văn bản đó trong khoảng 50 từ (Không cần giải thích, không cần đưa ra lý do, chỉ trả về tên hồ sơ).
    """

    payload = {
        "model": OLLAMA_TEXT_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"disable_thinking": True}
    }
    headers = {"Content-Type": "application/json"}

    try:
        response = requests.post(OLLAMA_TEXT_API_URL, headers=headers, data=json.dumps(payload), timeout=300)
        if response.status_code == 200:
            data = response.json()
            clean = re.sub(r"<think\b[^>]*>.*?</think>", "", data.get("response", data), flags=re.DOTALL)
            clean = re.sub(r"\n\s*\n+", "\n\n", clean).strip()
            return clean
        else:
            logger.error(f"Error: {response.status_code}, {response.text}")
            return ""
    except Exception as e:
        logger.error(f"Profile name LLM error: {e}")
        return ""


# =============================================================================

# ================= ID CARD EXTRACTION (PLACEHOLDER) =================
def call_llm_for_id_info(front_id_base64: str, back_id_base64: str) -> dict:
    """ID card extraction - placeholder."""
    logger.warning("call_llm_for_id_info is not fully implemented yet.")
    return {}


def call_llm_for_hoso_info(image_base64) -> dict:
    """Hoso info extraction - placeholder."""
    logger.warning("call_llm_for_hoso_info is not fully implemented yet.")
    return {}
# =====================================================================