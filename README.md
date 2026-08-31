# OmniMech Drawing to DXF Web App

기계 도면 이미지 또는 PDF를 분석하고 편집하여 DXF 파일로 변환하는 Streamlit 웹앱입니다.

## 실행 방법

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run streamlit_app.py
```

브라우저에 표시되는 주소로 접속한 뒤 도면을 업로드하면 됩니다.

## 주요 파일

- `streamlit_app.py`: 웹 화면과 DXF 생성 로직
- `05_split_views_ocr.py`: 도면 뷰 자동 분할 및 OCR 처리
- `01_ocr.py`: 공통 OCR 결과 처리 함수
- `.streamlit/config.toml`: Streamlit 테마와 업로드 설정
- `requirements.txt`: Python 패키지 목록

## 참고

OCR은 PaddleOCR을 사용합니다. 모델은 최초 실행 시 다운로드될 수 있으며 모델 캐시, 사용자 업로드, 생성 결과와 `.env` 파일은 Git에 포함되지 않습니다.
