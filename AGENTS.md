# 프로젝트 환경 시크릿 정보 및 가이드 문서

## 현재 프로젝트 가상환경 정보
이 프로젝트에서 사용하는 가상환경(Virtual Environment)에 대한 정보입니다. 프로젝트 의존성을 관리하거나 터미널에서 코드를 실행할 때 아래 환경을 활용해 주세요.

- **가상환경 타입**: `Conda`
- **가상환경 이름**: `prj1`

### 가상환경 활성화 방법
터미널에서 다음 명령어를 입력하면 활성화됩니다:
```bash
conda activate prj1
```

### 1회성 스크립트 실행 (가상환경 활성화 없이)
가상환경을 미리 활성화하지 않더라도 `conda run`을 사용해 즉시 스크립트를 실행할 수 있습니다:
```bash
conda run -n prj1 python 스크립트명.py
```

### 설치된 주요 프레임워크 
- **Python버전**: 3.12 
- **사용 중인 GPU**: NVIDIA GeForce RTX 4060 Laptop GPU
- **PyTorch 버전**: 2.5.1 (CUDA 11.8 지원, conda-forge 및 nvidia 채널 사용)
- **주요 외부 패키지**: `torch`, `torchvision`, `torchaudio`, `pillow` (v12.1.1), `requests`
