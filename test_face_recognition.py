"""
얼굴 인식 유사도 테스트 스크립트
=================================
2장의 이미지를 입력받아 동일 인물인지 판별합니다.

사용법:
    python test_face_recognition.py <이미지1> <이미지2> [--threshold 0.6] [--model VGG-Face]

지원 모델: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, ArcFace, SFace

필요 패키지:
    pip install deepface
"""

import argparse
import sys
import os
import time

from deepface import DeepFace


# ============================================================
# 기본 설정
# ============================================================
DEFAULT_THRESHOLD = 0.6   # 코사인 유사도 기본 임계값
DEFAULT_MODEL = "VGG-Face" # 기본 모델


def compare_faces(image1_path, image2_path, threshold=DEFAULT_THRESHOLD, model_name=DEFAULT_MODEL):
    """
    두 이미지의 얼굴을 비교하여 동일 인물인지 판별합니다.
    
    Args:
        image1_path: 첫 번째 이미지 경로
        image2_path: 두 번째 이미지 경로
        threshold: 유사도 임계값 (기본값: 0.6)
        model_name: 사용할 모델 (기본값: VGG-Face)
        
    Returns:
        (is_same_person, similarity, distance, model_threshold) 튜플
    """
    print("\n" + "=" * 55)
    print("        🔍 얼굴 인식 유사도 테스트")
    print("=" * 55)
    print(f"  이미지1 : {os.path.basename(image1_path)}")
    print(f"  이미지2 : {os.path.basename(image2_path)}")
    print(f"  모델    : {model_name}")
    print(f"  임계값  : {threshold:.2f} (코사인 유사도)")
    print("=" * 55)

    print(f"\n📦 모델 로딩 및 얼굴 분석 중...")
    start_time = time.time()

    try:
        # DeepFace.verify를 사용하여 두 얼굴을 비교
        result = DeepFace.verify(
            img1_path=image1_path,
            img2_path=image2_path,
            model_name=model_name,
            distance_metric="cosine",
            enforce_detection=True,
        )
    except ValueError as e:
        print(f"\n❌ 얼굴 검출 실패: {e}")
        return None, None, None, None
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        return None, None, None, None

    elapsed = time.time() - start_time

    # DeepFace는 cosine distance를 반환 (0에 가까울수록 유사)
    # 코사인 유사도 = 1 - 코사인 거리
    cosine_distance = result["distance"]
    cosine_similarity = 1.0 - cosine_distance
    model_threshold = result["threshold"]
    model_verified = result["verified"]

    # 사용자 임계값 기반 판정
    is_same = cosine_similarity >= threshold

    # 결과 출력
    print(f"   처리 시간: {elapsed:.2f}초\n")
    print("=" * 55)
    print("        📊 비교 결과")
    print("=" * 55)
    print(f"  코사인 유사도      : {cosine_similarity:.4f}")
    print(f"  코사인 거리        : {cosine_distance:.4f}")
    print(f"  사용자 임계값      : {threshold:.2f}")
    print(f"  모델 기본 임계값   : {model_threshold:.4f}")
    print(f"  모델 기본 판정     : {'동일 인물' if model_verified else '다른 인물'}")
    print()

    if is_same:
        print(f"  ✅ 판정: 동일 인물 (유사도 {cosine_similarity:.4f} >= {threshold:.2f})")
    else:
        print(f"  ❌ 판정: 다른 인물 (유사도 {cosine_similarity:.4f} < {threshold:.2f})")

    print("=" * 55 + "\n")

    return is_same, cosine_similarity, cosine_distance, model_threshold


def main():
    parser = argparse.ArgumentParser(
        description="두 이미지의 얼굴을 비교하여 동일 인물인지 판별합니다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python test_face_recognition.py image1.jpg image2.jpg
  python test_face_recognition.py image1.jpg image2.jpg --threshold 0.7
  python test_face_recognition.py image1.jpg image2.jpg --model Facenet512
        """,
    )
    parser.add_argument("image1", help="첫 번째 이미지 파일 경로")
    parser.add_argument("image2", help="두 번째 이미지 파일 경로")
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"코사인 유사도 임계값 (기본값: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=DEFAULT_MODEL,
        choices=["VGG-Face", "Facenet", "Facenet512", "OpenFace", "DeepFace", "ArcFace", "SFace"],
        help=f"사용할 얼굴 인식 모델 (기본값: {DEFAULT_MODEL})",
    )

    args = parser.parse_args()

    # 파일 존재 확인
    for img_path in [args.image1, args.image2]:
        if not os.path.exists(img_path):
            print(f"❌ 오류: 파일을 찾을 수 없습니다 - {img_path}")
            sys.exit(1)

    # 임계값 범위 검증
    if not 0.0 <= args.threshold <= 1.0:
        print(f"❌ 오류: 임계값은 0.0 ~ 1.0 사이여야 합니다 (입력값: {args.threshold})")
        sys.exit(1)

    # 얼굴 비교 실행
    is_same, similarity, distance, model_thresh = compare_faces(
        args.image1, args.image2, args.threshold, args.model
    )

    if is_same is None:
        print("\n⚠️  얼굴 검출에 실패하여 비교를 수행할 수 없습니다.")
        sys.exit(1)

    sys.exit(0 if is_same else 2)


if __name__ == "__main__":
    main()
