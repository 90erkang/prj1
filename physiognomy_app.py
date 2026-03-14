import os
import time
import shutil
import uuid
import math
import random
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import cv2
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# --- Model Imports ---
from deepface import DeepFace
from ultralytics import YOLO

# ============================================================
# Paths & Dirs
# ============================================================
OUTPUT_DIR = "phys_output"
TEMPLATES_DIR = "templates"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# Global models
# ============================================================
g: Dict[str, Any] = {"pose": None}

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🔮 관상 앱 시작 중 - 모델 로딩...")
    try:
        g["pose"] = YOLO("yolov8n-pose.pt")
        print("  ✅ YOLOv8n-pose 로드 완료")
    except Exception as e:
        print(f"  ❌ pose 모델 실패: {e}")
    print("🔮 앱 준비 완료!")
    yield
    g.clear()

# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(lifespan=lifespan, title="AI 관상가")
app.mount("/static", StaticFiles(directory=OUTPUT_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ============================================================
# 관상 해석 사전
# ============================================================
EMOTION_MAP = {
    "happy":    {"기운": "목성기운 ✨", "desc": "밝고 환한 기운이 넘쳐 사람을 끌어모으는 상입니다. 대인운이 극히 좋으며 사업과 대화에서 남다른 능력을 발휘합니다.", "bonus": {"연애운": 20, "재물운": 10}},
    "neutral":  {"기운": "토성기운 ⚖️", "desc": "안정되고 균형 잡힌 기운으로 신뢰를 받는 상입니다. 꾸준한 노력으로 결실을 맺는 전형적인 현실가형입니다.", "bonus": {"재물운": 15, "건강운": 10}},
    "sad":      {"기운": "수성기운 🌊", "desc": "내면이 깊고 감수성이 풍부한 상입니다. 예술·음악·문학 분야에서 남다른 재능을 발휘할 가능성이 높습니다.", "bonus": {"직업운": 15, "건강운": 5}},
    "angry":    {"기운": "화성기운 🔥", "desc": "강인한 의지와 불굴의 기운이 넘칩니다. 리더십이 뛰어나며 역경을 이겨내는 힘이 강합니다.", "bonus": {"직업운": 20, "총운": 5}},
    "surprise": {"기운": "천왕성기운 ⚡", "desc": "직관과 창의력이 넘치는 상입니다. 혁신적인 아이디어로 주변을 놀라게 하는 선구자형 인물입니다.", "bonus": {"재물운": 20, "직업운": 10}},
    "fear":     {"기운": "해왕성기운 🌙", "desc": "세심하고 신중한 기운이 돋보입니다. 치밀한 계획과 분석 능력이 탁월하여 전략 분야에서 두각을 나타냅니다.", "bonus": {"건강운": 15, "재물운": 10}},
    "disgust":  {"기운": "토성기운 🪐", "desc": "뚜렷한 주관과 높은 기준을 가진 상입니다. 완벽주의 성향이 강하여 맡은 일을 반드시 완성해내는 완결형 인물입니다.", "bonus": {"직업운": 20, "总운": 5}},
}

AGE_COMMENT = [
    (0,  24,  "용모가 젊고 생기가 넘칩니다. 앞날의 운세가 무궁무진하게 펼쳐질 시기입니다."),
    (25, 34,  "활력이 최고조에 달한 시기, 적극적인 도전이 크나큰 결실을 가져올 것입니다."),
    (35, 44,  "경험과 지혜가 조화를 이루는 전성기입니다. 지금이 가장 중요한 결정을 내릴 시기입니다."),
    (45, 54,  "원숙함과 통찰력이 빛나는 시기입니다. 주변에서 의지하고 신뢰하는 핵심 인물이 됩니다."),
    (55, 999, "인생의 깊이와 지혜가 얼굴에 새겨진 상입니다. 덕망으로 주변을 이끄는 어른의 기운이 풍깁니다."),
]

POSE_SHOULDER_COMMENT = [
    (0,   5,  "양 어깨가 수평에 가까운 균형 잡힌 자세입니다. 안정적이고 든든한 기운의 소유자입니다.", 20),
    (5,  15,  "어깨에 약간의 기울기가 느껴집니다. 현재 한쪽에 집중하는 에너지가 모여 있는 상태입니다.", 10),
    (15, 999, "어깨의 기울기가 뚜렷합니다. 창의적이고 개성 강한 포즈로, 독창적인 사고방식의 소유자입니다.", 5),
]

HEAD_TILT_COMMENT = [
    (0,   5,  "정면을 바라보는 당당한 자세입니다. 자신감과 결단력이 넘치는 기운을 가졌습니다.", 20),
    (5,  15,  "머리가 살짝 기울어진 개방적인 자세입니다. 경청하고 배려하는 사람임을 나타냅니다.", 12),
    (15, 999, "머리가 크게 기울어져 있습니다. 독특한 관점과 창의성을 가진 예술가형 기운이 감돕니다.", 8),
]

FORTUNE_BASE = {"총운": 55, "재물운": 50, "연애운": 50, "건강운": 55, "직업운": 50}

FORTUNE_ADVICE = {
    "총운":  ["큰 흐름을 믿고 나아가십시오. 오늘의 작은 선택이 내일의 큰 변화를 만듭니다.", "인내와 성실함이 빛나는 시기입니다. 꾸준함이 최고의 전략입니다.", "변화를 두려워하지 마십시오. 새로운 시도가 행운을 불러옵니다."],
    "재물운":["금전 관리에 신중을 기하되, 좋은 기회가 오면 과감히 잡으십시오.", "절약보다 투자의 마인드로 임하십시오. 지식에 투자하는 것이 최고의 재테크입니다.", "인맥이 재물을 불러옵니다. 사람과의 신뢰를 소중히 하십시오."],
    "연애운":["감정 표현이 서툴더라도 진심은 반드시 전달됩니다. 용기를 내십시오.", "주변의 가까운 사람에게서 소중한 인연을 발견하게 될 것입니다.", "혼자만의 시간을 통해 자신을 성장시키면 더 좋은 인연이 찾아옵니다."],
    "건강운":["충분한 수면과 규칙적인 식사가 최고의 보약입니다. 기초를 소중히 하십시오.", "활발한 활동이 건강을 지켜줍니다. 작은 운동 습관을 만들어보십시오.", "정신적 안정이 신체 건강의 근본입니다. 명상이나 산책을 추천드립니다."],
    "직업운":["전문성을 키우는 것이 가장 확실한 성공의 길입니다. 꾸준히 배우십시오.", "팀워크와 소통 능력이 빛나는 시기입니다. 협력을 통해 큰 성과를 만드십시오.", "새로운 분야에 도전해보십시오. 변화 속에 기회가 숨어 있습니다."],
}

OVERALL_TEMPLATES = [
    "{name_aura}을 타고난 당신은 {age_desc} {pose_tip} 오늘의 총운 지수는 {total_score}점으로, AI 관상 데이터베이스 상위 {rank}%에 해당하는 길상(吉相)입니다.",
    "당신의 관상에는 {name_aura}이 서려 있습니다. {age_desc} {pose_tip} 현재의 기운 지수는 {total_score}점이며, 이는 대단히 {eval_word} 상(相)에 속합니다.",
    "AI 관상 분석 결과: {name_aura}의 기운이 가득한 얼굴입니다. {age_desc} {pose_tip} 운세 총점 {total_score}점으로 행운이 따르는 시기입니다.",
]

def clamp(val, lo=0, hi=100):
    return max(lo, min(hi, int(val)))

def get_age_comment(age):
    for lo, hi, comment in AGE_COMMENT:
        if lo <= age <= hi:
            return comment
    return AGE_COMMENT[-1][2]

def analyze_pose_keypoints(keypoints_data):
    """YOLOv8 키포인트 분석: 머리 기울기, 어깨 높이 차이 계산"""
    result = {"shoulder_diff": 0, "head_tilt": 0, "avg_conf": 0, "pose_comment": "", "pose_score_bonus": 10}
    
    if keypoints_data is None or len(keypoints_data) == 0:
        result["pose_comment"] = "인물의 포즈를 명확히 감지하지 못했습니다. 전신이 보이는 사진을 사용하면 포즈 관상을 더 정확하게 볼 수 있습니다."
        return result
    
    try:
        kp = keypoints_data[0].xy.cpu().numpy()[0]  # [17, 2]
        conf = keypoints_data[0].conf.cpu().numpy()[0] if keypoints_data[0].conf is not None else np.ones(17)
        
        avg_conf = float(np.mean(conf))
        result["avg_conf"] = round(avg_conf * 100, 1)
        
        # COCO Keypoint index
        # 0=nose, 1=left_eye, 2=right_eye, 5=left_shoulder, 6=right_shoulder
        NOSE, L_EYE, R_EYE, L_SHOULDER, R_SHOULDER = 0, 1, 2, 5, 6
        
        # 어깨 높이 차이
        ls, rs = kp[L_SHOULDER], kp[R_SHOULDER]
        if ls[0] > 0 and rs[0] > 0:
            shoulder_diff = abs(ls[1] - rs[1])
            result["shoulder_diff"] = round(shoulder_diff, 1)
        
        # 머리(코) 기울기: 코와 양 눈 중점의 x 차이
        nose_pt = kp[NOSE]
        le_pt, re_pt = kp[L_EYE], kp[R_EYE]
        if nose_pt[0] > 0 and le_pt[0] > 0 and re_pt[0] > 0:
            eye_cx = (le_pt[0] + re_pt[0]) / 2
            head_tilt = abs(nose_pt[0] - eye_cx)
            result["head_tilt"] = round(head_tilt, 1)
        
        # 코멘트 결정
        sd = result["shoulder_diff"]
        for lo, hi, comment, bonus in POSE_SHOULDER_COMMENT:
            if lo <= sd < hi:
                result["pose_comment"] = comment
                result["pose_score_bonus"] = bonus
                break
        
        ht = result["head_tilt"]
        for lo, hi, ht_comment, ht_bonus in HEAD_TILT_COMMENT:
            if lo <= ht < hi:
                result["pose_comment"] += f" {ht_comment}"
                result["pose_score_bonus"] += ht_bonus
                break
                
    except Exception as e:
        result["pose_comment"] = "포즈 분석 중 일부 키포인트를 읽지 못했습니다."
    
    return result

def generate_fortune(face_attrs: dict, pose_result: dict) -> dict:
    """운세 점수 + 코멘트 + 총평 생성"""
    emotion = face_attrs.get("dominant_emotion", "neutral")
    age = face_attrs.get("age", 30)
    gender = face_attrs.get("dominant_gender", "unknown")
    
    em = EMOTION_MAP.get(emotion, EMOTION_MAP["neutral"])
    fortune = dict(FORTUNE_BASE)
    
    # 감정 보너스 적용
    for k, v in em.get("bonus", {}).items():
        if k in fortune:
            fortune[k] += v
    
    # 포즈 보너스
    pose_bonus = pose_result.get("pose_score_bonus", 10)
    fortune["총운"] += pose_bonus // 2
    fortune["건강운"] += pose_bonus // 2
    
    # 키포인트 신뢰도로 추가 보너스
    avg_conf = pose_result.get("avg_conf", 0)
    if avg_conf > 80:
        for k in fortune:
            fortune[k] += 5
    
    # 나이 보너스 (젊을수록 총운+)
    if age < 30:
        fortune["총운"] += 8
    elif age > 50:
        fortune["총운"] += 5
        fortune["재물운"] += 5
    
    # 클램프
    fortune = {k: clamp(v + random.randint(-3, 3)) for k, v in fortune.items()}
    
    # 조언 문구
    advice = {k: random.choice(FORTUNE_ADVICE[k]) for k in fortune}
    
    # 총평 생성
    total_score = clamp(sum(fortune.values()) // len(fortune))
    rank = clamp(100 - total_score + random.randint(-5, 10), 1, 50)
    age_desc = get_age_comment(age)
    pose_tip = pose_result.get("pose_comment", "").split(".")[0] + "." if pose_result.get("pose_comment") else ""
    
    eval_word = "길하고 복된" if total_score >= 70 else ("평안하고 안정된" if total_score >= 55 else "발전 가능성이 풍부한")
    
    overall_tmpl = random.choice(OVERALL_TEMPLATES)
    overall = overall_tmpl.format(
        name_aura=em["기운"],
        age_desc=age_desc,
        pose_tip=pose_tip,
        total_score=total_score,
        rank=rank,
        eval_word=eval_word,
    )
    
    return {
        "fortune": fortune,
        "advice": advice,
        "overall": overall,
        "total_score": total_score,
        "aura": em["기운"],
        "aura_desc": em["desc"],
        "emotion_kr": {"happy": "행복", "neutral": "평온", "sad": "슬픔", "angry": "열정", "surprise": "놀라움", "fear": "신중", "disgust": "확고"}.get(emotion, emotion),
        "age_comment": age_desc,
        "gender_kr": "남성" if "Man" in gender or "man" in gender else ("여성" if "Wom" in gender or "wom" in gender else gender),
        "age": age,
        "pose": pose_result,
    }

# ============================================================
# Routes
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("physiognomy.html", {"request": request})


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(request: Request, image: UploadFile = File(...)):
    suffix = os.path.splitext(image.filename)[1] or ".jpg"
    tmp_path = os.path.join(OUTPUT_DIR, f"tmp_{uuid.uuid4().hex}{suffix}")
    
    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(image.file, f)
    image.file.close()
    
    ctx = {"request": request}
    
    try:
        start = time.time()
        
        # 1. 얼굴 분석 (DeepFace)
        face_attrs = {}
        face_error = None
        try:
            analysis = DeepFace.analyze(
                img_path=tmp_path,
                actions=["age", "gender", "emotion"],
                enforce_detection=True,
                silent=True,
            )
            if isinstance(analysis, list):
                analysis = analysis[0]
            face_attrs = {
                "age": int(analysis.get("age", 30)),
                "dominant_gender": analysis.get("dominant_gender", "unknown"),
                "dominant_emotion": analysis.get("dominant_emotion", "neutral"),
                "emotion_scores": analysis.get("emotion", {}),
            }
        except Exception as e:
            face_error = str(e)
            face_attrs = {"age": 30, "dominant_gender": "unknown", "dominant_emotion": "neutral", "emotion_scores": {}}
        
        # 2. 포즈 분석 (YOLOv8n-pose)
        pose_result_raw = {"pose_comment": "", "pose_score_bonus": 10, "avg_conf": 0}
        pose_img_path = None
        person_count = 0
        if g["pose"] is not None:
            try:
                results = g["pose"](tmp_path)
                r = results[0]
                person_count = len(r.keypoints) if r.keypoints else 0
                pose_result_raw = analyze_pose_keypoints(r.keypoints)
                
                # 시각화 이미지 저장
                annotated = r.plot()
                pose_filename = f"pose_{uuid.uuid4().hex[:8]}.jpg"
                pose_img_path = os.path.join(OUTPUT_DIR, pose_filename)
                cv2.imwrite(pose_img_path, annotated)
                ctx["pose_image_url"] = f"/static/{pose_filename}"
            except Exception as e:
                pose_result_raw["pose_comment"] = f"포즈 분석 오류: {e}"
        
        # 3. 운세 생성
        fortune_data = generate_fortune(face_attrs, pose_result_raw)
        fortune_data["person_count"] = person_count
        fortune_data["face_error"] = face_error
        fortune_data["processing_ms"] = round((time.time() - start) * 1000, 1)
        
        ctx.update(fortune_data)
        ctx["success"] = True
        
    except Exception as e:
        ctx["error"] = str(e)
        ctx["success"] = False
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    
    return templates.TemplateResponse("physiognomy.html", ctx)
