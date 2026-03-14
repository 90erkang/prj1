import os
import time
import shutil
import uuid
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

import cv2
import torch
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# --- Model Imports ---
from deepface import DeepFace
import torchvision.models as models
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
from torchvision.transforms.functional import to_tensor, to_pil_image
from ultralytics import YOLO

# ============================================================
# Basic Settings & Paths
# ============================================================
OUTPUT_DIR = "api_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEMPLATES_DIR = "templates"
os.makedirs(TEMPLATES_DIR, exist_ok=True)

DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(DEFAULT_TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = DEFAULT_TESSERACT_PATH

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# Global Model Variables (Loaded during startup)
# ============================================================
global_models: Dict[str, Any] = {
    "classification": None,
    "class_categories": None,
    "classification_preprocess": None,
    
    "detection": None,
    "detection_classes": [
        '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
        'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
        'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
        'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
        'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
        'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
        'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
        'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
        'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
    ],
    
    "pose": None
}

# ============================================================
# FastAPI Lifespan (Load Models)
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 API Server is starting. Loading models...")
    
    # 1. Image Classification Model (MobileNetV3)
    try:
        print("  - Loading MobileNetV3...")
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        cls_model = models.mobilenet_v3_small(weights=weights).to(device)
        cls_model.eval()
        global_models["classification"] = cls_model
        global_models["classification_preprocess"] = weights.transforms()
        
        # Determine paths considering current working directory might vary
        # Fall back to typical imagenet lists if text file absent, but rely on user's downloaded file for now
        labels_path = "imagenet_classes.txt"
        if os.path.exists(labels_path):
            with open(labels_path, "r", encoding="utf-8") as f:
                global_models["class_categories"] = [s.strip() for s in f.readlines()]
    except Exception as e:
        print(f"Warning: Failed to load Classification model: {e}")

    # 2. Object Detection Model (SSDLite)
    try:
        print("  - Loading SSDLite MobileNetV3...")
        det_weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        det_model = ssdlite320_mobilenet_v3_large(weights=det_weights).to(device)
        det_model.eval()
        global_models["detection"] = det_model
    except Exception as e:
        print(f"Warning: Failed to load Detection model: {e}")
        
    # 3. Pose Estimation (YOLOv8n-pose)
    try:
        print("  - Loading YOLOv8n-pose...")
        pose_model = YOLO('yolov8n-pose.pt')
        global_models["pose"] = pose_model
    except Exception as e:
        print(f"Warning: Failed to load Pose model: {e}")

    # DeepFace and Tesseract are loaded dynamically or exist externally
    print("✅ All models loaded. Application is ready.")
    
    yield  # Server runs here
    
    print("Shutdown: Cleaning up models...")
    global_models.clear()
    
# ============================================================
# Application Setup
# ============================================================
app = FastAPI(lifespan=lifespan, title="Deep Learning API Test Server", version="1.0")

# Static file serving: serve the api_output directory at /static
app.mount("/static", StaticFiles(directory=OUTPUT_DIR), name="static")

# Jinja2 template setup
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ============================================================
# Utilities
# ============================================================
def save_upload_file_tmp(upload_file: UploadFile) -> str:
    try:
        suffix = os.path.splitext(upload_file.filename)[1]
        tmp_path = os.path.join(OUTPUT_DIR, f"tmp_{uuid.uuid4().hex}{suffix}")
        with open(tmp_path, "wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)
        return tmp_path
    finally:
        upload_file.file.close()

def put_text_korean(img, text, position, font_size, color):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("malgun.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ============================================================
# Frontend Routes (Jinja2)
# ============================================================

@app.get("/detect", response_class=HTMLResponse)
async def detect_page(request: Request):
    """객체 탐지 프론트엔드 페이지"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/detect", response_class=HTMLResponse)
async def detect_submit(
    request: Request,
    image: UploadFile = File(...),
    threshold: float = Form(0.5)
):
    """이미지를 업로드받아 객체 탐지를 수행하고 결과 페이지를 반환합니다."""
    if global_models["detection"] is None:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": "탐지 모델이 로드되지 않았습니다."
        })

    tmp_img = save_upload_file_tmp(image)
    try:
        start_time = time.time()

        img_pil = Image.open(tmp_img).convert("RGB")
        img_tensor = to_tensor(img_pil).to(device)

        with torch.no_grad():
            results = global_models["detection"]([img_tensor])
            if device.type == "cuda":
                torch.cuda.synchronize()

        result = results[0]
        boxes = result['boxes']
        scores = result['scores']
        labels = result['labels']

        mask = scores > threshold
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]

        detections = []
        coco_classes = global_models["detection_classes"]
        cv2_img = cv2.imread(tmp_img)

        for i in range(len(boxes)):
            class_idx = labels[i].item()
            score = scores[i].item()
            cls_name = coco_classes[class_idx] if class_idx < len(coco_classes) else "Unknown"
            box = boxes[i].cpu().numpy().tolist()

            detections.append({
                "class_name": cls_name,
                "confidence": round(score * 100, 2),
            })

            x1, y1, x2, y2 = map(int, box)
            # Draw box
            cv2.rectangle(cv2_img, (x1, y1), (x2, y2), (0, 80, 255), 3)
            # Label background
            label_text = f"{cls_name} {score*100:.1f}%"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(cv2_img, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), (0, 80, 255), -1)
            cv2.putText(cv2_img, label_text, (x1 + 2, max(th, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        output_filename = f"det_{uuid.uuid4().hex[:8]}.jpg"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, cv2_img)

        elapsed = round((time.time() - start_time) * 1000, 1)

        return templates.TemplateResponse("index.html", {
            "request": request,
            "result_image": f"/static/{output_filename}",
            "detections": detections,
            "detection_count": len(detections),
            "elapsed_ms": elapsed,
            "threshold": threshold,
        })
    except Exception as e:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": f"처리 중 오류 발생: {str(e)}"
        })
    finally:
        if os.path.exists(tmp_img): os.remove(tmp_img)


# ============================================================
# API Endpoints
# ============================================================

@app.post("/api/v1/face-recognition")
async def face_recognition(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
    threshold: float = Form(0.6),
    model: str = Form("VGG-Face")
):
    """
    얼굴 인식 API:
    2장의 이미지를 입력받아 동일 인물인지 판별 후 결과를 JSON으로 반환합니다.
    """
    tmp_img1 = save_upload_file_tmp(image1)
    tmp_img2 = save_upload_file_tmp(image2)
    
    try:
        start_time = time.time()
        result = DeepFace.verify(
            img1_path=tmp_img1,
            img2_path=tmp_img2,
            model_name=model,
            distance_metric="cosine",
            enforce_detection=True,
        )
        elapsed = time.time() - start_time
        
        cosine_distance = result["distance"]
        cosine_similarity = 1.0 - cosine_distance
        is_same = bool(cosine_similarity >= threshold)
        
        return JSONResponse({
            "success": True,
            "result": {
                "is_same_person": is_same,
                "cosine_similarity": cosine_similarity,
                "cosine_distance": cosine_distance,
                "threshold_used": threshold,
                "model": model,
                "processing_time_sec": round(elapsed, 4)
            }
        })
    except ValueError as e:
        return JSONResponse({"success": False, "error": f"얼굴 검출 실패: {e}"}, status_code=400)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        # Cleanup temp file
        if os.path.exists(tmp_img1): os.remove(tmp_img1)
        if os.path.exists(tmp_img2): os.remove(tmp_img2)


@app.post("/api/v1/image-classification")
async def image_classification(image: UploadFile = File(...)):
    """
    이미지 분류 API:
    MobileNetV3를 이용하여 상위 5개의 클래스와 예측 확률을 반환합니다.
    """
    if global_models["classification"] is None:
        return JSONResponse({"success": False, "error": "Model not loaded"}, status_code=500)
        
    tmp_img = save_upload_file_tmp(image)
    try:
        start_time = time.time()
        
        input_image = Image.open(tmp_img).convert('RGB')
        preprocess = global_models["classification_preprocess"]
        input_tensor = preprocess(input_image)
        input_batch = input_tensor.unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = global_models["classification"](input_batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
                
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top5_prob, top5_catid = torch.topk(probabilities, 5)
        
        categories = global_models.get("class_categories")
        if not categories:
            # Generate dummy if missing
            categories = [f"Class {i}" for i in range(1000)]
            
        predictions = []
        for i in range(top5_prob.size(0)):
            class_idx = top5_catid[i].item()
            pred_score = top5_prob[i].item()
            predictions.append({
                "class_name": categories[class_idx],
                "confidence": round(pred_score * 100, 2)
            })
            
        elapsed = time.time() - start_time
        
        return JSONResponse({
            "success": True,
            "result": {
                "predictions": predictions,
                "processing_time_sec": round(elapsed, 4)
            }
        })
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        if os.path.exists(tmp_img): os.remove(tmp_img)


@app.post("/api/v1/object-detection")
async def object_detection(
    image: UploadFile = File(...),
    threshold: float = Form(0.5)
):
    """
    객체 탐지 API:
    SSDLite를 이용하여 객체를 탐지하고 바운딩 박스를 반환합니다.
    결과 이미지는 서버의 output 디렉토리에 저장됩니다.
    """
    if global_models["detection"] is None:
        return JSONResponse({"success": False, "error": "Model not loaded"}, status_code=500)
        
    tmp_img = save_upload_file_tmp(image)
    try:
        start_time = time.time()
        
        img_pil = Image.open(tmp_img).convert("RGB")
        img_tensor = to_tensor(img_pil).to(device)
        
        with torch.no_grad():
            results = global_models["detection"]([img_tensor])
            if device.type == "cuda":
                torch.cuda.synchronize()
                
        result = results[0]
        boxes = result['boxes']
        scores = result['scores']
        labels = result['labels']

        mask = scores > threshold
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]
        
        detections = []
        coco_classes = global_models["detection_classes"]
        
        # Load image with cv2 for drawing
        cv2_img = cv2.imread(tmp_img)
        
        for i in range(len(boxes)):
            class_idx = labels[i].item()
            score = scores[i].item()
            cls_name = coco_classes[class_idx] if class_idx < len(coco_classes) else "Unknown"
            
            box = boxes[i].cpu().numpy().tolist() # [x1, y1, x2, y2]
            
            detections.append({
                "class_name": cls_name,
                "confidence": round(score * 100, 2),
                "box": [round(b, 2) for b in box]
            })
            
            # Draw on image
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(cv2_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(cv2_img, f"{cls_name} {score*100:.1f}%", (x1, max(15, y1 - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Save result image
        output_filename = f"det_{uuid.uuid4().hex[:8]}.jpg"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, cv2_img)
        
        elapsed = time.time() - start_time
        
        return JSONResponse({
            "success": True,
            "result": {
                "detection_count": len(detections),
                "detections": detections,
                "saved_image_path": output_path,
                "processing_time_sec": round(elapsed, 4)
            }
        })
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        if os.path.exists(tmp_img): os.remove(tmp_img)


@app.post("/api/v1/ocr")
async def ocr(image: UploadFile = File(...)):
    """
    한글 OCR API:
    pytesseract를 이용하여 문자 및 바운딩 박스를 추출합니다.
    """
    tmp_img = save_upload_file_tmp(image)
    try:
        start_time = time.time()
        
        img = cv2.imread(tmp_img)
        if img is None:
            raise ValueError("Failed to read image")
            
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # pytesseract OCR 실행
        data = pytesseract.image_to_data(rgb_img, lang='kor+eng', output_type=pytesseract.Output.DICT)
        
        n_boxes = len(data['text'])
        extracted_texts = []
        
        for i in range(n_boxes):
            conf = data['conf'][i]
            text = data['text'][i].strip()
            
            if int(conf) > 30 and text:
                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                
                extracted_texts.append({
                    "text": text,
                    "confidence": int(conf),
                    "box": [x, y, x + w, y + h]
                })
                
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                text_pos = (x, max(0, y - 25))
                img = put_text_korean(img, text, text_pos, font_size=20, color=(255, 0, 0))

        # Save result image
        output_filename = f"ocr_{uuid.uuid4().hex[:8]}.jpg"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, img)

        elapsed = time.time() - start_time
        
        return JSONResponse({
            "success": True,
            "result": {
                "detected_count": len(extracted_texts),
                "texts": extracted_texts,
                "saved_image_path": output_path,
                "processing_time_sec": round(elapsed, 4)
            }
        })
    except pytesseract.TesseractNotFoundError:
        return JSONResponse({"success": False, "error": "Tesseract Engine is not installed or configured."}, status_code=500)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        if os.path.exists(tmp_img): os.remove(tmp_img)


@app.post("/api/v1/pose-estimation")
async def pose_estimation(image: UploadFile = File(...)):
    """
    포즈 추정 API:
    YOLOv8n-pose 모델을 이용하여 인물의 골격을 추출합니다.
    """
    if global_models["pose"] is None:
        return JSONResponse({"success": False, "error": "Model not loaded"}, status_code=500)
        
    tmp_img = save_upload_file_tmp(image)
    try:
        start_time = time.time()
        
        results = global_models["pose"](tmp_img)
        result = results[0]
        
        person_count = 0
        if result.keypoints is not None:
            person_count = len(result.keypoints)
            
        annotated_img = result.plot()
        
        output_filename = f"pose_{uuid.uuid4().hex[:8]}.jpg"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, annotated_img)
        
        elapsed = time.time() - start_time

        return JSONResponse({
            "success": True,
            "result": {
                "person_count": person_count,
                "saved_image_path": output_path,
                "processing_time_sec": round(elapsed, 4)
            }
        })
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        if os.path.exists(tmp_img): os.remove(tmp_img)
