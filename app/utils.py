# app/utils.py
import os
import boto3
import pdf2image
import requests
import time
import logging
from urllib.parse import urlparse

import re
import psycopg2
from PyPDF2 import PdfReader
from PIL import Image, ImageEnhance, ImageFilter
import math
from typing import Tuple, Union, Optional
import cv2
import numpy as np
from deskew import determine_skew
import multiprocessing
from PyPDF2 import PdfReader


logger = logging.getLogger(__name__)

import unicodedata
def clean_text(text):
    BANG_XOA_DAU = str.maketrans(
        "ÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴáàảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ",
        "A"*17 + "D" + "E"*11 + "I"*5 + "O"*17 + "U"*11 + "Y"*5 + "a"*17 + "d" + "e"*11 + "i"*5 + "o"*17 + "u"*11 + "y"*5
    )
    if not unicodedata.is_normalized("NFC", text):
        text = unicodedata.normalize("NFC", text)
    return text.translate(BANG_XOA_DAU)

def get_template_name(CustomerID, ConfigTemplateID, logger):
    try:
        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST"),
            database=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PW")
        )
        cursor = conn.cursor()
        query = """
        SELECT s.name FROM sampleconfigdocuments s
        WHERE s.id = %s AND s.companyid = %s AND s.status != 99
        LIMIT 1;
        """
        cursor.execute(query, (ConfigTemplateID, CustomerID))
        row = cursor.fetchone()
        
        template_name = row[0] if row else ""
        logger.info(f"DB query for ({CustomerID}, {ConfigTemplateID}) found template name: '{template_name}'")

        cursor.close()
        conn.close()
        return template_name

    except Exception as e:
        logger.error(f"Error loading template name from database: {e}")
        # Fallback to a default name to prevent total failure
        return ""



# --- UPDATED: S3 Download function with better endpoint parsing ---
def download_from_s3(s3_url: str, local_path: str, access_key: str, secret_key: str, endpoint: str) -> tuple[str, str]:
    """
    Download a file from S3/Minio to a local path using provided credentials.
    """
    # pattern = r"^(https?://[\d.]+:\d+)"
    # base_endpoint = ""
    # match = re.match(pattern, endpoint)
    # if match:
    #     base_endpoint = match.group(0)
    # else:
    #     logger.warning(f"Endpoint URL '{endpoint}' does not match expected pattern. Using as-is.")
    #     base_endpoint = endpoint

    try:
        s3_config = {
            'endpoint_url': endpoint,
            'aws_access_key_id': access_key,
            'aws_secret_access_key': secret_key,
            'region_name': os.getenv("S3_REGION", "us-east-1"),
            'use_ssl': os.getenv("S3_SSL", "False").lower() in ('true', '1', 't'),
        }
        
        s3_client = boto3.client('s3', **s3_config)
        
        parsed_url = urlparse(s3_url)
        if parsed_url.scheme != 's3':
            raise ValueError(f"Not an S3 URL: {s3_url}")
        
        bucket = parsed_url.netloc
        key = parsed_url.path.lstrip('/')
        
        logger.info(f"Downloading from bucket: {bucket}, key: {key}")
        response = s3_client.get_object(Bucket=bucket, Key=key)
        content_type = response.get('ContentType', 'application/octet-stream')
        
        os.makedirs(local_path, exist_ok=True)
        
        file_name = os.path.basename(key)
        file_path = os.path.join(local_path, file_name)
        
        with open(file_path, 'wb') as f:
            f.write(response['Body'].read())
            
        logger.info(f"File downloaded successfully to {file_path}")
        return file_path, content_type
    except Exception as e:
        logger.error(f"Error downloading file from S3: {e}", exc_info=True)
        raise

# --- OTHER UTILS (UNCHANGED) ---
def convertPDFImage(pdf_file_path: str, output_folder: str) -> list[str]:
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    try:
        thread_count = multiprocessing.cpu_count()
        print(f"Số logical CPU cores: {thread_count}")
        images = pdf2image.convert_from_path(pdf_file_path,dpi=100, thread_count=thread_count)
        image_paths = []
        for i, image in enumerate(images):
            image_path = os.path.join(output_folder, f"page_{i+1}.jpg")
            image.save(image_path, "JPEG", quality=85, optimize=True)
            image_paths.append(image_path)
        return image_paths
    except Exception as e:
        raise


def get_pdf_metadata(pdf_path: str) -> dict:
    """
    Extract metadata from a PDF file.
    """
    try:
        reader = PdfReader(pdf_path)
        metadata = reader.metadata
        logger.info(f"Extracted metadata from {pdf_path}: {metadata}")
        return metadata
    except Exception as e:
        logger.error(f"Error extracting metadata from PDF {pdf_path}: {e}")
        return {}


def rotate_image(
    image: np.ndarray, 
    angle: float, 
    background: Union[int, Tuple[int, int, int]] = (255, 255, 255)
) -> np.ndarray:
    """
    Xoay ảnh với góc cho trước
    """
    if abs(angle) < 0.1:  # Không cần xoay nếu góc quá nhỏ
        return image
        
    old_height, old_width = image.shape[:2]
    angle_radian = math.radians(angle)
    
    # Tính kích thước mới sau khi xoay
    width = abs(np.sin(angle_radian) * old_height) + abs(np.cos(angle_radian) * old_width)
    height = abs(np.sin(angle_radian) * old_width) + abs(np.cos(angle_radian) * old_height)

    # Tạo ma trận xoay
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    rot_mat[1, 2] += (width - old_width) / 2
    rot_mat[0, 2] += (height - old_height) / 2
    
    return cv2.warpAffine(
        image, 
        rot_mat, 
        (int(round(height)), int(round(width))), 
        borderValue=background
    )

import numpy as np
import os
def find_skew(gray, delta=0.2, limit=5):
    """
    Tìm góc nghiêng của ảnh bằng projection profile (rất chính xác với nghiêng nhẹ 1-5°)
    gray: ảnh grayscale
    delta: bước quét (độ)
    limit: giới hạn quét +/- độ
    """
    angles = np.arange(-limit, limit + delta, delta)
    scores = []

    h, w = gray.shape
    center = (w // 2, h // 2)

    for angle in angles:
        # xoay ảnh thử
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # tính projection theo hàng
        projection = np.sum(rotated, axis=1)

        # score = độ biến thiên (variance) của histogram
        # khi ảnh thẳng → histogram sắc nét → variance cao
        score = np.var(projection)
        scores.append(score)

    # lấy góc có score lớn nhất
    best_angle = angles[np.argmax(scores)]
    return best_angle


def deskew(image):
    """
    Deskew đơn giản bằng find_skew()
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = find_skew(gray)

    print("Detected skew angle:", angle)

    # xoay ngược lại
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def deskew_image(image: np.ndarray, scale_factor: float = 0.15) -> Tuple[np.ndarray, float]:
    """
    Xoay thẳng ảnh bị nghiêng
        Args:
        image: Ảnh input (BGR format từ cv2)
        scale_factor: Tỷ lệ thu nhỏ để tính góc nhanh hơn
        Returns:
        (rotated_image, detected_angle)
    """
    try:
        # Thu nhỏ ảnh để tính góc nhanh hơn
        small_image = cv2.resize(image, None, fx=scale_factor, fy=scale_factor)
        
        # Detect skew angle
        angle = determine_skew(small_image)
        
        if angle is None or abs(angle) < 0.1:
            return image, 0.0
            
        # Giới hạn góc xoay hợp lý (tránh xoay quá nhiều)
        angle = max(-45, min(45, angle))
        
        # Xoay ảnh gốc với góc đã detect
        rotated = rotate_image(image, angle, (255, 255, 255))
        
        return rotated, angle
        
    except Exception as e:
        logger.warning(f"Failed to deskew image: {e}")
        return image, 0.0


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV format"""
    # Convert PIL to RGB if needed
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')
    
    # PIL to numpy array
    numpy_image = np.array(pil_image)
    
    # RGB to BGR for OpenCV
    cv2_image = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
    
    return cv2_image


def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """Convert OpenCV format to PIL Image"""
    # BGR to RGB
    rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    
    # Numpy array to PIL
    pil_image = Image.fromarray(rgb_image)
    
    return pil_image


def convertPDFImage_OCR_with_deskew(
    pdf_file_path: str, 
    output_folder: str,
    dpi: int = 150,
    batch_size: int = 10,
    enable_deskew: bool = True,
    deskew_scale_factor: float = 0.15,
    angle_threshold: float = 0.5
) -> list[str]:
    """
    Chuyển đổi PDF thành ảnh tối ưu cho OCR với tính năng deskew
    
    Args:
        pdf_file_path: Đường dẫn file PDF
        output_folder: Thư mục lưu ảnh
        dpi: Độ phân giải (150 recommended cho OCR)
        batch_size: Số trang xử lý cùng lúc
        enable_deskew: Có bật tính năng deskew không
        deskew_scale_factor: Tỷ lệ thu nhỏ ảnh để detect góc
        angle_threshold: Ngưỡng góc tối thiểu để thực hiện xoay
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    logger.info(f"Converting PDF for OCR: {pdf_file_path} at {dpi} DPI")
    if enable_deskew:
        logger.info(f"Deskew enabled with scale factor: {deskew_scale_factor}")
    
    start_time = time.time()
    total_skew_time = 0.0
    skewed_pages = 0
    
    try:
        reader = PdfReader(pdf_file_path)
        total_pages = len(reader.pages)
        image_paths = []
        
        for start_page in range(1, total_pages + 1, batch_size):
            end_page = min(start_page + batch_size - 1, total_pages)
            
            # Convert batch với DPI tối ưu
            images = pdf2image.convert_from_path(
                pdf_file_path,
                first_page=start_page,
                last_page=end_page,
                dpi=dpi,
                fmt='RGB',
                thread_count=1
            )
            
            for i, pil_image in enumerate(images):
                page_num = start_page + i
                
                # Deskew nếu được enable
                if enable_deskew:
                    skew_start = time.time()
                    
                    # Convert PIL to CV2
                    cv2_image = pil_to_cv2(pil_image)
                    
                    # Perform deskew
                    deskewed_cv2, detected_angle = deskew_image(
                        cv2_image, 
                        scale_factor=deskew_scale_factor
                    )
                    
                    # Convert back to PIL if image was rotated
                    if abs(detected_angle) >= angle_threshold:
                        pil_image.close()  # Close original
                        pil_image = cv2_to_pil(deskewed_cv2)
                        skewed_pages += 1
                        logger.debug(f"Page {page_num}: Deskewed by {detected_angle:.2f}°")
                    
                    skew_time = time.time() - skew_start
                    total_skew_time += skew_time
                
                # Lưu ảnh
                image_path = os.path.join(output_folder, f"page_{page_num:04d}.jpg")
                
                pil_image.save(
                    image_path,
                    "JPEG",
                    quality=95,
                    optimize=True,
                    dpi=(dpi, dpi)
                )
                image_paths.append(image_path)
                pil_image.close()
            
            del images
            logger.info(f"Processed pages {start_page}-{end_page}/{total_pages}")
        
        # Logging kết quả
        elapsed_time = time.time() - start_time
        logger.info(f"Converted {total_pages} pages in {elapsed_time:.2f}s")
        logger.info(f"Average: {elapsed_time/total_pages:.2f}s per page")
        
        if enable_deskew:
            logger.info(f"Deskew stats: {skewed_pages}/{total_pages} pages rotated")
            logger.info(f"Total deskew time: {total_skew_time:.2f}s")
            logger.info(f"Average deskew time: {total_skew_time/total_pages:.3f}s per page")
        
        return image_paths
        
    except Exception as e:
        logger.error(f"Failed to convert PDF {pdf_file_path}: {e}")
        raise

def send_webhook_sync(url: str, data: dict):
    # ... (same as before) ...
    logger.info(f"Sending webhook to {url}")
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(
                url, json=data, headers={"Content-Type": "application/json"}, timeout=30.0
            )
            response.raise_for_status()
            logger.info(f"Webhook sent successfully to {url}, status: {response.status_code}")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Attempt {attempt + 1} failed sending webhook to {url}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    logger.error(f"Failed to send webhook to {url} after {max_retries} attempts.")
    return False



def variants(name: str):
    """Sinh ra các biến thể để kiểm tra."""
    return {
        "origin": name,
        "lower": name.lower(),
        "clean": clean_text(name)
    }

def process_text(text: str, list_co_quan: list) -> Optional[str]:
    text_clean = clean_text(text)
    text_lower = text.lower()

    for cq in list_co_quan:
        # 1) Kiểm tra trùng khớp hoàn toàn
        if text == cq["origin"] or text_lower == cq["lower"] or text_clean == cq["clean"]:
            return text

        # 2) Kiểm tra bắt đầu bằng tên cơ quan
        if (
            text.startswith(cq["origin"]) or
            text_lower.startswith(cq["lower"]) or
            text_clean.startswith(cq["clean"])
        ):
            text = text[len(cq["origin"]):]
            return text.replace("\n", " ").upper() + " " + cq["origin"]

    # 3) Mặc định
    text = text.replace("\n", " ")
    if text.startswith(" "):
        return text[1:].upper()
    return text.upper()


def is_box_in_top_left(x1, y1, x2, y2, image_width, image_height, ratio=0.5):
    region_w = image_width * ratio
    region_h = image_height * ratio
    return x2 <= region_w and y2 <= region_h



import cv2
import numpy as np
from io import BytesIO
from PIL import Image


def detect_and_warp(image_input):
    """
    image_input: bytes OR PIL.Image OR OpenCV image (numpy array BGR)
    Returns: PIL.Image (RGB) của ảnh đã warp
    """
    from io import BytesIO
    import numpy as np
    import cv2
    from PIL import Image

    # Nếu là bytes -> decode
    if isinstance(image_input, (bytes, bytearray)):
        nparr = np.frombuffer(image_input, np.uint8)
        img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif isinstance(image_input, Image.Image):
        # PIL -> OpenCV BGR
        img_cv = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
    elif isinstance(image_input, np.ndarray):
        img_cv = image_input
    else:
        raise ValueError("image_input phải là bytes, PIL.Image, hoặc numpy.ndarray")

    # --- (Tiền xử lý + tìm contour + warp) ---
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Không tìm thấy contour!")

    largest = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

    if len(approx) != 4:
        # Nếu không tìm được 4 điểm, ta có thể fallback: dùng boundingRect
        x, y, w, h = cv2.boundingRect(largest)
        warped_cv = img_cv[y:y+h, x:x+w]
    else:
        pts = approx.reshape(4, 2).astype("float32")
        # order points
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        rect = np.zeros((4, 2), dtype="float32")
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]

        (tl, tr, br, bl) = rect
        widthA = np.linalg.norm(br - bl)
        widthB = np.linalg.norm(tr - tl)
        maxWidth = int(max(widthA, widthB))
        heightA = np.linalg.norm(tr - br)
        heightB = np.linalg.norm(tl - bl)
        maxHeight = int(max(heightA, heightB))

        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype="float32")

        M = cv2.getPerspectiveTransform(rect, dst)
        warped_cv = cv2.warpPerspective(img_cv, M, (maxWidth, maxHeight))

    # Convert BGR -> RGB PIL.Image
    warped_pil = Image.fromarray(cv2.cvtColor(warped_cv, cv2.COLOR_BGR2RGB))
    return warped_pil


def is_full_caps_word(word: str) -> bool:
    letters = [c for c in word if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters)


def insert_newline_after_title(text: str) -> str:
    words = text.split()
    current = []
    title = None
    title_end_idx = 0

    for i, w in enumerate(words):
        if is_full_caps_word(w):
            current.append(w)
            title_end_idx = i
        else:
            break

    if not current:
        # không có loại văn bản
        return text

    title = " ".join(current)

    # vị trí kết thúc title trong text gốc
    pos = text.find(title)
    if pos == -1:
        return text

    after_title = pos + len(title)

    # nếu sau title đã là newline → bỏ qua
    if after_title < len(text) and text[after_title] == "\n":
        return text

    # nếu sau title là space rồi newline → bỏ qua
    if text[after_title:after_title+2] == " \n":
        return text

    # chèn newline
    return text[:after_title] + "\n" + text[after_title:].lstrip()
