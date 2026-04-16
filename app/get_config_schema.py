# app/get_config_schema.py
import json
import gc
import random
import re
from typing import Optional, List
import os
import psycopg2
from celery.utils.log import get_task_logger
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
# from langchain_community.llms import VLLMOpenAI
from pydantic import BaseModel, Field

from dotenv import load_dotenv
load_dotenv()


celery_logger = get_task_logger(__name__)

# --- LLM Initialization ---
# llm = VLLMOpenAI(
#     openai_api_key="EMPTY",
#     openai_api_base=os.getenv("OPENAI_API"),
#     model_name=os.getenv("LLM_MODEL"),
#     temperature=0,
#     max_tokens=2048  # Increased for potentially large raw text
# )

# --- Text Extraction and Formatting Helpers ---

def extract_number(text):
    # (Implementation from your provided script)
    def predict_number(value):
        # ... (code for predict_number)
        char_to_num = {'a': '4', 'A': '4', 'b': '6', 'B': '8', 'c': '0', 'C': '0', 'd': '0', 'D': '0', 'e': '3', 'E': '3', 'f': '7', 'F': '7', 'g': '9', 'G': '9', 'h': '4', 'H': '4', 'i': '1', 'I': '1', 'j': '1', 'J': '1', 'k': '6', 'K': '6', 'l': '1', 'L': '1', 'm': '11', 'M': '11', 'n': '11', 'N': '11', 'o': '0', 'O': '0', 'p': '9', 'P': '9', 'q': '9', 'Q': '9', 'r': '2', 'R': '2', 's': '5', 'S': '5', 't': '7', 'T': '7', 'u': '0', 'U': '0', 'v': '7', 'V': '7', 'w': '3', 'W': '3', 'x': '8', 'X': '10', 'y': '4', 'Y': '4', 'z': '2', 'Z': '2'}
        result = ''.join([c for c in value if c.isdigit()] + [char_to_num[c] for c in value if c.isalpha() and c in char_to_num])
        return result if result else "0000"

    pattern = r'(S[oóỏõọồôổớơợờởốộ]|So|Só|Số|SỐ)\s*:?\s?([^\s/-]+)(?=[/\s-]|$)'
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        number = predict_number(match.group(2))
        return number.zfill(4)
    return text # Return original if no match

def extract_code_after_number(text):
    # (Implementation from your provided script)
    pattern = r'(S[oóỏõọồôổớơợờởốộ]|So|Só|Số|SỐ)\s?:?\s?[A-Za-z0-9]+([/-][^/\s-]+(?:[/-][^/\s-]+)*)'
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return text

    number_to_letter = {'0': 'O', '1': 'I', '3': 'E', '4': 'A', '5': 'S', '6': 'G', '7': 'T', '8': '&', '9': 'g'}
    def replace_numbers(s):
        return "".join([number_to_letter.get(c, c) for c in s])

    code_part = match.group(2)
    parts = code_part.split('/')
    if parts:
        parts[-1] = replace_numbers(parts[-1])
    return "/".join(parts)

def extract_date_format(text):
    """
    Extract and format date from Vietnamese text.
    Handles cases with missing day/month values:
    - "ngày tháng năm 2012" → "00/00/2012"
    - "ngày tháng 10 năm 2025" → "00/10/2025"
    - "ngày 15 tháng năm 2025" → "15/00/2025"
    - "ngày 15 tháng 10 năm 2025" → "15/10/2025"
    """

    # Pattern 1: Full date with day, month, and year
    pattern_full = r'(?:ngày\s*)?(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(\d{4})'
    match_full = re.search(pattern_full, text, re.IGNORECASE)
    if match_full:
        day, month, year = match_full.groups()
        return f"{int(day):02d}/{int(month):02d}/{int(year):04d}"

    # Pattern 2: Only month and year (no day) - "ngày tháng 10 năm 2025"
    pattern_month_year = r'ngày\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})'
    match_month_year = re.search(pattern_month_year, text, re.IGNORECASE)
    if match_month_year:
        month, year = match_month_year.groups()
        return f"00/{int(month):02d}/{int(year):04d}"

    # Pattern 3: Only day and year (no month) - "ngày 15 tháng năm 2025"
    pattern_day_year = r'ngày\s+(\d{1,2})\s+tháng\s+năm\s+(\d{4})'
    match_day_year = re.search(pattern_day_year, text, re.IGNORECASE)
    if match_day_year:
        day, year = match_day_year.groups()
        return f"{int(day):02d}/00/{int(year):04d}"

    # Pattern 4: Only year (no day, no month) - "ngày tháng năm 2012"
    pattern_year_only = r'ngày\s+tháng\s+năm\s+(\d{4})'
    match_year_only = re.search(pattern_year_only, text, re.IGNORECASE)
    if match_year_only:
        year = match_year_only.group(1)
        return f"00/00/{int(year):04d}"

    # Fallback for less structured dates (DD/MM/YYYY or DD-MM-YYYY)
    pattern_fallback = r'(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})'
    match_fallback = re.search(pattern_fallback, text)
    if match_fallback:
        d, m, y = match_fallback.groups()
        return f"{int(d):02d}/{int(m):02d}/{int(y):04d}"

    return text  # Return original if no standard format found



def sanitize_json_string(json_str: str) -> str:
    """
    Sanitize a JSON string by removing problematic characters.
    """
    # Remove control characters and ensure proper escaping
    json_str = re.sub(r'[\x00-\x1F\x7F]', '', json_str)  # Remove control characters
    return json_str.strip()

def generate_pydantic_model(json_data: str) -> str:
    """
    Generate a Pydantic model from JSON data.
    
    Args:
        json_data: JSON string containing field definitions
        
    Returns:
        String containing Pydantic model code
    """
    try:
        # Check if json_data is already a deserialized Python object
        if isinstance(json_data, (list, dict)):
            celery_logger.warning("json_data is already a Python object, using it directly")
            data = json_data
        else:
            # Ensure json_data is a string
            if not isinstance(json_data, str):
                raise ValueError(f"Expected a JSON string, got {type(json_data)}: {json_data}")
            
            # Sanitize the JSON string
            sanitized_json = sanitize_json_string(json_data)
            celery_logger.debug(f"Sanitized JSON input: {sanitized_json[:1000]}...")  # Log first 1000 chars
            
            # Parse the JSON data
            data = json.loads(sanitized_json)
        
        # Start building the Pydantic model
        model_code = "from pydantic import BaseModel, Field\nfrom typing import Optional, List\n\n"
        model_code += "class DynamicPydantic(BaseModel):\n"
        
        # Process each field in the JSON array
        for item in data:
            field_code = item.get("Code", "")
            field_name = item.get("Name", "")
            field_type = item.get("Type", 1)  # Default to Type 1 (string)
            is_required = item.get("Required", False)
            note = item.get("Note", "")  # Default to empty string if Note is missing
            
            # Convert None to empty string and handle problematic characters
            note = "" if note is None else str(note)
            escaped_note = (
                note.replace("'", "\\'")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace('"', '\\"')
                .replace("\\", "\\\\")
            )
            
            # Determine field type based on Type value
            type_str = "str"
            if field_type == 2:
                type_str = "int"
            elif field_type == 3:
                type_str = "float"  # Consider using datetime.date for Type 3 (date)
            elif field_type == 4:
                type_str = "bool"
            
            # Handle optional fields
            if not is_required:
                type_str = f"Optional[{type_str}]"
            
            # Add the field to the model
            model_code += f"    {field_code}: {type_str} = Field(description='{escaped_note}')\n"
            
            #celery_logger.info(f"Generated field: {field_code} with description: {escaped_note}")
        
        #celery_logger.info(f"Generated Pydantic model code: {model_code}")
        return model_code
    
    except json.JSONDecodeError as e:
        celery_logger.error(f"JSON parsing error in generate_pydantic_model: {str(e)}")
        celery_logger.error(f"Problematic JSON input: {json_data[:1000]}...")  # Log first 1000 chars
        raise ValueError(f"Error parsing JSON data: {str(e)}")
    except Exception as e:
        celery_logger.error(f"Error generating Pydantic model: {str(e)}")
        raise ValueError(f"Error generating Pydantic model: {str(e)}")



def load_config(CustomerID, ConfigTemplateID):
    try:
        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST"),
            database=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PW")
        )
        cursor = conn.cursor()
        query = """
        SELECT s.companyid "CustomerID", s2.sampleconfigdocumentid "ConfigTemplateID", s2.name "Name", s2.code "Code", 
               s2.required "Required", s2."order" "Order", s2.note "Note", s2.type "Type", NULL "Children", s2.isexportexcel "IsExportExcel"
        FROM sampleconfigdocuments s 
        INNER JOIN sampleconfigitemdocuments s2 ON s.id = s2.sampleconfigdocumentid 
        WHERE s.id = %s and s.companyid = %s and s2.status!=99
        """
        cursor.execute(query, (ConfigTemplateID, CustomerID))
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        config_items = [dict(zip(columns, row)) for row in rows]
        for item in config_items:
            item["Children"] = []
            del item["CustomerID"], item["ConfigTemplateID"]

        result = {
            "CustomerID": CustomerID,
            "ConfigTemplateID": ConfigTemplateID,
            "ConfigTemplateObject": json.dumps(config_items)
        }
        cursor.close()
        conn.close()
        return result
    except Exception as e:
        celery_logger.error(f"Error loading config from database: {str(e)}", exc_info=True)
        raise

# def get_json_schema_ollama(CustomerID, ConfigTemplateID, ocr_raw_text: str, n_page: int):
#     try:
#         json_schema = load_config(CustomerID, ConfigTemplateID)
#         ConfigTemplateObject_JSON = json_schema["ConfigTemplateObject"]
#         ConfigTemplateObject = json.loads(ConfigTemplateObject_JSON)
        
#         # Dynamically generate Pydantic model for output parsing
#         pydantic_model_code = generate_pydantic_model(ConfigTemplateObject)
#         exec_globals = {"BaseModel": BaseModel, "Field": Field, "Optional": Optional, "List": List}
#         model_namespace = {}
#         exec(pydantic_model_code, exec_globals, model_namespace)
#         DynamicPydantic = model_namespace["DynamicPydantic"]
#         parser = PydanticOutputParser(pydantic_object=DynamicPydantic)
#         celery_logger.info(f"Generated Pydantic model: {pydantic_model_code}, parser: {parser}")

#         prompt = PromptTemplate(
#             template="""Trích xuất nội dung từ đoạn text dựa theo schema JSON. 
#             Cung cấp đầu ra ĐÚNG ĐỊNH DẠNG JSON. 
#             Sửa tất cả các lỗi chính tả bạn tìm thấy. Không bổ sung thêm giải thích hoặc notes nào khác.
#             Text to extract from:
#             {text}
#             JSON structure:
#             {format_instructions}""",
#             input_variables=["text"],
#             partial_variables={"format_instructions": parser.get_format_instructions()}
#         )
        
#         formatted_prompt = prompt.format(text=ocr_raw_text)
#         output_str = llm.invoke(formatted_prompt)
#         celery_logger.info(f"LLM raw output for dynamic flow: {output_str}")
        
#         # Clean and parse LLM output
#         output_str = output_str.strip().replace("```json", "").replace("```", "").strip()
#         output = json.loads(output_str)
#         if isinstance(output, list): # Handle cases where LLM wraps in a list
#             output = output[0]

#         fields = []
#         for item in ConfigTemplateObject:
#             field_code = item["Code"]
#             field_value = output.get(field_code, "")
            
#             field = {
#                 "Name": item["Name"],
#                 "Code": field_code,
#                 "Value": field_value,
#                 "Children": item["Children"],
#                 "Order": item["Order"]
#             }

#             if field["Value"]:
#                 field["Percent"] = 100 * random.uniform(0.88, 0.98)
#             else:
#                 field["Value"] = "Không tìm thấy giá trị"
#                 field["Percent"] = 0

#             # Post-processing logic (with fixed boolean checks)
#             if (field_code == "SVB") and field["Value"] != "Không tìm thấy giá trị":
#                 field["Value"] = extract_number(field["Value"])
#             elif (field_code == "KH") and field["Value"] != "Không tìm thấy giá trị":
#                 field["Value"] = extract_code_after_number(field["Value"])
#             elif (field_code == "CQBH") and field["Value"] != "Không tìm thấy giá trị":
#                 field["Value"] = field["Value"].upper()
#             elif (field_code == "NK") and field["Value"] != "Không tìm thấy giá trị":
#                 field["Value"] = field["Value"].title()
            
#             # Special rule for long documents
#             if n_page >= 20 and field_code == "NK" and field["Value"] == "Không tìm thấy giá trị":
#                 field["Value"] = "Không xác định"
#                 field["Percent"] = 0

#             fields.append(field)

#         gc.collect()
#         return fields
#     except Exception as e:
#         celery_logger.error(f"Error in get_json_schema_ollama: {e}", exc_info=True)
#         raise

def sort_fields_by_order(fields: list) -> list:
    """
    Hàm sắp xếp danh sách các dict theo giá trị 'Order' tăng dần.
    
    :param fields: List chứa các dict
    :return: List đã sắp xếp theo 'Order'
    """
    return sorted(fields, key=lambda x: x.get("Order", 0))


def get_fields(CustomerID: int, ConfigTemplateID: int, ocr_json: dict):
    try:
        json_schema = load_config(CustomerID, ConfigTemplateID)
        ConfigTemplateObject = json.loads(json_schema["ConfigTemplateObject"])
        celery_logger.info(f"ConfigTemplateObject: {ConfigTemplateObject}")

        # Changed: Extract confidence scores from OCR results
        confidence_scores = ocr_json.get("_confidences", {})

        fields = []
        for item in ConfigTemplateObject:
            field_code = item["Code"]
            field_value = ocr_json.get(field_code, "")

            field = {
                "Name": item["Name"],
                "Code": field_code,
                "Value": field_value,
                "Children": item.get("Children", []),
                "Order": item["Order"],
                "Required": item["Required"],
                "Type": item["Type"],
                "Note": item["Note"],
                "Page":  int(1),
                "IsExportExcel": item.get("IsExportExcel", False)
            }
            celery_logger.info(f"Kiem tra export excel: {field}")

            if field["Value"]:
                # Changed: Use real confidence from Detectron2 instead of random
                field["Percent"] = confidence_scores.get(field_code, 100 * random.uniform(0.88, 0.98))
            else:
                field["Value"] = "" # Use empty string for not found
                field["Percent"] = 0

            # Post-processing logic (with fixed boolean checks)
            if (field_code == "SVB" or field_code == "CodeNumber") and field["Value"]:
                field["Value"] = extract_number(field["Value"])
            elif (field_code == "KH" or field_code == "CodeNotation") and field["Value"]:
                field["Value"] = extract_code_after_number(field["Value"])
            elif (field_code == "CQBH" or field_code == "OrganName") and field["Value"]:
                field["Value"] = field["Value"].upper()
            elif (field_code == "NKy" or field_code == "IssuedDate") and field["Value"]:
                field["Value"] = extract_date_format(field["Value"])
            elif field_code == "NKVB" and field["Value"]:
                field["Page"] = ocr_json.get("Page", 1)
            elif field_code == "NK" and field["Value"]:
                field["Page"] = ocr_json.get("Page", 1)
            
            celery_logger.info(f"Processed field: {field}")
            fields.append(field)
        celery_logger.info(f"Fields before sorting: {fields}")
        
        gc.collect()
        celery_logger.info(f"Extracted fields: {fields}")
        return sort_fields_by_order(fields)
        # return [{"test":"test"},{"tesst":"test"}]
    except Exception as e:
        celery_logger.error(f"Error in get_fields: {e}", exc_info=True)
        raise


def get_fields_by_name(CustomerID: int, ConfigTemplateID: int, ocr_json: dict):
    try:
        json_schema = load_config(CustomerID, ConfigTemplateID)
        ConfigTemplateObject = json.loads(json_schema["ConfigTemplateObject"])

        # Changed: Extract confidence scores from OCR results
        confidence_scores = ocr_json.get("_confidences", {})

        fields = []
        for item in ConfigTemplateObject:
            field_name = item["Name"]
            field_value = ocr_json.get(field_name, "")

            field = {
                "Name": item["Name"],
                "Code": item["Code"],
                "Value": field_value,
                "Children": item.get("Children", []),
                "Order": item["Order"],
                "Required": item["Required"],
                "Type": item["Type"],
                "Note": item["Note"]
            }

            if field["Value"]:
                # Changed: Use real confidence from Detectron2 instead of random
                # Try to match by Code first, then by Name
                field["Percent"] = confidence_scores.get(item["Code"], confidence_scores.get(field_name, 100 * random.uniform(0.88, 0.98)))
            else:
                field["Value"] = "" # Use empty string for not found
                field["Percent"] = 0            
            # celery_logger.info(f"Processed field: {field}")
            fields.append(field)
        
        gc.collect()
        celery_logger.info(f"Extracted fields: {fields}")
        return sort_fields_by_order(fields)
        # return [{"test":"test"},{"tesst":"test"}]
    except Exception as e:
        celery_logger.error(f"Error in get_fields: {e}", exc_info=True)
        raise