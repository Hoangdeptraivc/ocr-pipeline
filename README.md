# 📄 README – Hướng dẫn chạy dự án OCR Pipeline

## 🚀 Giới thiệu

Dự án OCR pipeline gồm:

* Detectron2: detect layout tài liệu
* Celery: xử lý OCR bất đồng bộ
* FastAPI: cung cấp API

---

## ⚙️ Yêu cầu hệ thống

* Python = 3.10
* Redis
* Linux / WSL / Windows
* Khuyến nghị: dùng virtual environment

---

## 📦 Cài đặt

```bash
git clone <repo_url>
cd <project_folder>

python -m venv venv
```

### Kích hoạt môi trường

**Linux / WSL**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### Cài thư viện

```bash
pip install -r requirements.txt
```

---


Mở 4 terminal riêng:

#### 1. Detectron

```bash
python detectron2_api.py
```

#### 2. Redis

```bash
redis-server
```

#### 3. Celery

```bash
celery -A app.celery_app worker --loglevel=info --concurrency=2
```

#### 4. FastAPI

```bash
uvicorn app.main_celery:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🌐 API

* Base URL: http://localhost:8000
* Swagger Docs: http://localhost:8000/docs

---

## 📌 Thứ tự chạy

1. Detectron
2. Redis
3. Celery
4. FastAPI

---

## ⚠️ Lưu ý

* Nên chạy trong virtual environment
* Nếu lỗi Celery → kiểm tra Redis
* Nếu lỗi model → kiểm tra path `.pth`
* Không nên set `concurrency` quá cao (dễ full RAM)

---


-