import torch
import torchvision.models as models
from PIL import Image
import urllib.request
import time
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description="가벼운 이미지 분류 모델(MobileNetV3) 테스트")
    parser.add_argument('--image', type=str, default=None, help='테스트할 이미지 경로 (입력하지 않으면 기본 개 이미지 다운로드)')
    parser.add_argument('--benchmark', action='store_true', help='성능 측정을 위해 100번 반복 실행합니다.')
    args = parser.parse_args()

    print("=== GPU 기반 가벼운 이미지 분류 모델(MobileNetV3) 테스트 ===")
    
    # 1. GPU 사용 가능 여부 확인
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ GPU 사용 : {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("⚠️ GPU를 찾을 수 없습니다. CPU를 사용합니다.")
    
    # 2. 모델 로드
    print("\n[1/4] MobileNetV3-Small 모델 로딩 중...")
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model = model.to(device)
    model.eval()

    preprocess = weights.transforms()

    # 3. 이미지 준비
    if args.image and os.path.exists(args.image):
        image_path = args.image
        print(f"\n[2/4] 사용자 이미지({image_path})를 사용합니다.")
    else:
        image_url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
        image_path = "sample_dog.jpg"
        if not os.path.exists(image_path):
            print("\n[2/4] 기본 테스트 이미지 다운로드 중...")
            urllib.request.urlretrieve(image_url, image_path)
        else:
            print("\n[2/4] 기존 기본 이미지(sample_dog.jpg)를 사용합니다.")
            
    # 클래스 레이블 준비
    labels_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    labels_path = "imagenet_classes.txt"
    if not os.path.exists(labels_path):
        urllib.request.urlretrieve(labels_url, labels_path)
    with open(labels_path, "r", encoding="utf-8") as f:
        categories = [s.strip() for s in f.readlines()]

    # 4. 이미지 전처리
    print("[3/4] 이미지 전처리 중...")
    try:
        input_image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"이미지 로드 실패: {e}")
        return
        
    input_tensor = preprocess(input_image)
    input_batch = input_tensor.unsqueeze(0).to(device)

    # 5. 추론 및 벤치마크
    print("[4/4] 모델 추론 실행 중...\n")
    
    # 워밍업 1회
    if device.type == "cuda":
        with torch.no_grad():
            _ = model(input_batch)
        torch.cuda.synchronize()
    else:
        with torch.no_grad():
            _ = model(input_batch)

    if args.benchmark:
        print("성능 측정(Benchmark)을 위해 100회 반복 추론을 시작합니다...")
        start_time = time.time()
        for _ in range(100):
            with torch.no_grad():
                _ = model(input_batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
        end_time = time.time()
        
        avg_time = (end_time - start_time) * 1000 / 100
        print(f"\n🔥 100회 평균 추론 소요 시간: {avg_time:.2f} ms")
        print(f"🔥 초당 처리 가능 프레임 (FPS): {1000/avg_time:.1f} FPS")
        
    else:
        start_time = time.time()
        with torch.no_grad():
            output = model(input_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        end_time = time.time()
        
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top5_prob, top5_catid = torch.topk(probabilities, 5)

        print(f"⏱️ 1회 추론 소요 시간: {(end_time - start_time)*1000:.2f} ms\n")
        print("📊 [분류 결과 상위 5개]")
        print("-" * 40)
        for i in range(top5_prob.size(0)):
            class_name = categories[top5_catid[i]]
            prob = top5_prob[i].item() * 100
            print(f"{i+1}. {class_name:20s}: {prob:5.2f}%")
        print("-" * 40)
        print("\n💡 팁: 평균 속도를 정확히 측정하려면 '--benchmark' 옵션을 추가해서 실행해보세요.")

if __name__ == "__main__":
    main()
