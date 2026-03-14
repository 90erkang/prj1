import argparse
import os
import requests
import cv2
import numpy as np
from PIL import ImageFont, ImageDraw, Image
import pytesseract

# Tesseract executable default path on Windows
DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def download_sample_image(save_path="sample_korean_text.jpg"):
    """Downloads a sample image containing Korean text if none is provided."""
    print("No image provided. Downloading a sample image...")
    # Replacing with a more reliable text image
    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6f/Korean_Stop_Sign.jpg/640px-Korean_Stop_Sign.jpg"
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

def put_text_korean(img, text, position, font_size, color):
    """Draws Korean text on an OpenCV image using PIL."""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    try:
        font = ImageFont.truetype("malgun.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()

    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def check_tesseract():
    """Checks if Tesseract is installed and configured."""
    # Check if user set the environment variable or if it's in the default path
    if os.path.exists(DEFAULT_TESSERACT_PATH):
        pytesseract.pytesseract.tesseract_cmd = DEFAULT_TESSERACT_PATH
        return True
    else:
        try:
            # Check if it's in system PATH
            pytesseract.get_tesseract_version()
            return True
        except pytesseract.TesseractNotFoundError:
            print("\nError: Tesseract-OCR 엔진을 찾을 수 없습니다.")
            print("Windows 사용자의 경우 https://github.com/UB-Mannheim/tesseract/wiki 에서 설치해야 합니다.")
            print(f"설치 후 기본 경로는 {DEFAULT_TESSERACT_PATH} 입니다.")
            print("설치 시 반드시 'Additional language data'에서 'Korean'을 선택하세요.\n")
            return False

def main():
    parser = argparse.ArgumentParser(description="Tesseract OCR을 이용한 한글 OCR 테스트 스크립트")
    parser.add_argument("--image", type=str, help="테스트할 이미지의 경로를 입력하세요.")
    args = parser.parse_args()

    if not check_tesseract():
        return

    # 1. Decide which image to use
    image_path = args.image
    if not image_path:
        image_path = "sample_korean_text.jpg"
        if not os.path.exists(image_path):
            download_sample_image(image_path)
    
    if not os.path.exists(image_path):
        print("Error: 모델을 실행할 이미지가 없습니다.")
        return

    print(f"\n--- Tesseract OCR 시작 ---")
    print(f"이미지 경로: {image_path}")

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: 이미지를 읽을 수 없습니다 ({image_path}).")
        return
        
    # Convert image to RGB for pytesseract
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 2. Run OCR using image_to_data
    print("텍스트 추출 중... (언어: 한국어+영어)")
    try:
        # Get data including bounding boxes, confidences, and text
        # lang='kor+eng' requests both Korean and English
        data = pytesseract.image_to_data(rgb_img, lang='kor+eng', output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractError as e:
        print(f"OCR 실행 중 오류가 발생했습니다: {e}")
        print("참고: 'kor' 언어 데이터가 설치되어 있는지 확인하세요.")
        return

    # 3. Visualization & Output
    n_boxes = len(data['text'])
    detected_count = 0
    
    box_color = (0, 255, 0)
    text_color = (255, 0, 0)

    for i in range(n_boxes):
        # Filter out low confidence or empty text
        conf = data['conf'][i]
        text = data['text'][i].strip()
        
        # Only consider results with confidence > 30 and non-empty text
        if int(conf) > 30 and text:
            detected_count += 1
            print(f"검출 텍스트: '{text}' (신뢰도: {conf})")
            
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            
            # Draw bounding box
            cv2.rectangle(img, (x, y), (x + w, y + h), box_color, 2)
            
            # Draw text
            text_pos = (x, max(0, y - 25))
            img = put_text_korean(img, text, text_pos, font_size=20, color=text_color)

    if detected_count == 0:
        print("결과: 해당 이미지에서 유의미한 텍스트를 검출하지 못했습니다.")
    else:
        print(f"결과: {detected_count}개의 텍스트 블록이 검출되었습니다.")

    # Save the output image
    output_path = "output_ocr.jpg"
    cv2.imwrite(output_path, img)
    print(f"\n시각화 결과가 '{output_path}'에 저장되었습니다.")
    
    # Display the result
    print("결과 이미지를 띄웁니다. 아무 키나 누르면 창이 닫힙니다.")
    h, w = img.shape[:2]
    max_w, max_h = 1000, 800
    if w > max_w or h > max_h:
        scale = min(max_w/w, max_h/h)
        display_img = cv2.resize(img, (int(w*scale), int(h*scale)))
    else:
        display_img = img

    cv2.imshow("Tesseract OCR Result", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
