import argparse
import os
import requests
import cv2
from ultralytics import YOLO

def download_sample_image(save_path="sample_human.jpg"):
    """Downloads a sample image if none is provided."""
    print("No image provided. Downloading a sample image...")
    # A generic full-body image from Unsplash
    url = "https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?q=80&w=600&auto=format&fit=crop"
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Sample image successfully downloaded to {save_path}")
        return save_path
    except Exception as e:
        print(f"Failed to download image: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="가벼운 모델(YOLOv8n-pose)을 이용한 포즈 추정 테스트 스크립트")
    parser.add_argument("--image", type=str, help="테스트할 이미지의 경로를 입력하세요.")
    args = parser.parse_args()

    # 1. Decide which image to use
    image_path = args.image
    if not image_path:
        image_path = "sample_human.jpg"
        if not os.path.exists(image_path):
            download_sample_image(image_path)
    
    if not os.path.exists(image_path):
        print("Error: 모델을 실행할 이미지가 없습니다.")
        return

    print(f"\n--- 포즈 추정 시작 ---")
    print(f"이미지 경로: {image_path}")

    # 2. Load the lightweight pose estimation model
    # YOLOv8n-pose (nano version) is very small and fast
    model_name = 'yolov8n-pose.pt'
    print(f"모델 로딩 중... ({model_name}) - 첫 실행 시 다운로드될 수 있습니다.")
    try:
        model = YOLO(model_name)
    except Exception as e:
        print(f"모델 로딩 실패: {e}")
        return

    # 3. Run inference
    print("포즈 추론 중...")
    results = model(image_path)
    
    # 4. Visualization & Output
    # The results list contains an object for each image processed
    # We only processed one image, so we take results[0]
    result = results[0]
    
    # Check if any poses were detected
    if not result.keypoints or len(result.keypoints) == 0:
        print("결과: 해당 이미지에서 포즈를 검출하지 못했습니다.")
    else:
        print(f"결과: {len(result.keypoints)}명의 사람 포즈가 검출되었습니다.")

    # Plot the results onto the original image
    annotated_img = result.plot() 
    
    # Save the output image
    output_path = "output_pose.jpg"
    cv2.imwrite(output_path, annotated_img)
    print(f"시각화 결과가 '{output_path}'에 저장되었습니다.")
    
    # Display the result using OpenCV
    print("결과 이미지를 띄웁니다. 아무 키나 누르면 창이 닫힙니다.")
    cv2.imshow("Pose Estimation Result", annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
