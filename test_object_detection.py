import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
from torchvision.utils import draw_bounding_boxes
from torchvision.transforms.functional import to_tensor, to_pil_image
from PIL import Image
import urllib.request
import time
import os
import argparse

# COCO 데이터셋의 91개 클래스 레이블
COCO_CLASSES = [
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
]

def main():
    parser = argparse.ArgumentParser(description="가벼운 객체 탐지(SSDLite) 모델 테스트")
    parser.add_argument('--image', type=str, default=None, help='테스트할 이미지 경로')
    parser.add_argument('--threshold', type=float, default=0.5, help='탐지 임계값 (기본: 0.5)')
    args = parser.parse_args()

    print("=== GPU 기반 가벼운 객체 탐지 모델(SSDLite MobileNetV3) 테스트 ===")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ 사용 장치 : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # 1. 모델 준비
    print("\n[1/4] 모델 로드 중...")
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model = model.to(device)
    model.eval()

    # 2. 이미지 준비
    if args.image and os.path.exists(args.image):
        image_path = args.image
        print(f"[2/4] 사용자 이미지({image_path})를 로드합니다.")
    else:
        # 고양이와 개가 창밖에 있는 사진 (수정된 안전한 URL)
        image_url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
        image_path = "sample_detection.jpg"
        if not os.path.exists(image_path):
            print("[2/4] 샘플 이미지를 다운로드 중...")
            try:
                urllib.request.urlretrieve(image_url, image_path)
            except Exception as e:
                print(f"다운로드 실패: {e}")
                return
        else:
            print("[2/4] 기존 샘플 이미지를 사용합니다.")

    # 3. 이미지 읽기 및 전처리
    print("[3/4] 이미지 열기 및 전처리 중...")
    try:
        img_pil = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"이미지 열기 실패: {e}")
        return

    img_tensor = to_tensor(img_pil).to(device)
    
    # 시각화 박스를 그리기 위한 uint8 이미지 텐서
    img_uint8 = torch.tensor(img_tensor.cpu().numpy() * 255, dtype=torch.uint8)

    # 4. 모델 추론
    print("[4/4] 모델 객체 탐지(Inference) 실행 중...")
    if device.type == 'cuda':
        torch.cuda.synchronize()
        
    start = time.time()
    with torch.no_grad():
        results = model([img_tensor])
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end = time.time()

    print(f"\n⏱️ 1회 추론 소요 시간: {(end - start)*1000:.2f} ms")

    # 5. 결과 필터링
    result = results[0]
    boxes = result['boxes']
    scores = result['scores']
    labels = result['labels']

    mask = scores > args.threshold
    boxes = boxes[mask]
    scores = scores[mask]
    labels = labels[mask]

    print(f"\n📊 임계값({args.threshold})을 넘는 {len(boxes)}개의 객체 탐지:")
    print("-" * 50)
    
    labels_with_scores = []
    if len(boxes) == 0:
        print("⚠️ 탐지된 객체가 없습니다. 임계값을 낮춰보세요.")
    else:
        for i in range(len(boxes)):
            class_idx = labels[i].item()
            score = scores[i].item()
            cls_name = COCO_CLASSES[class_idx] if class_idx < len(COCO_CLASSES) else "Unknown"
            
            label_text = f"{cls_name} ({score*100:.1f}%)"
            labels_with_scores.append(label_text)
            print(f"{i+1}. {cls_name:15s} 정확도: {score*100:5.1f}%")
    print("-" * 50)

    # 6. 이미지 위에 박스 그리고 저장 / 팝업
    if len(boxes) > 0:
        print("\n🎨 이미지에 시각화 박스를 병합하여 화면에 표시합니다...")
        
        # 바운딩 박스를 이미지 텐서 위에 그림
        drawn_tensor = draw_bounding_boxes(
            img_uint8, 
            boxes.cpu(), 
            labels=labels_with_scores, 
            colors="red", 
            width=3
        )
        
        # PIL 이미지로 변환하여 팝업 뷰어 띄우기
        drawn_img = to_pil_image(drawn_tensor)
        
        save_path = "detection_result.jpg"
        drawn_img.save(save_path)
        print(f"✅ 결과가 '{save_path}'라는 파일로도 저장되었습니다!")
        
        # 화면에 즉시 표시
        drawn_img.show()

if __name__ == "__main__":
    main()
