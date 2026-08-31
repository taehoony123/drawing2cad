# OmniMech Drawing to DXF Prototype

OmniMech의 치수 포함 기계도면을 입력으로 받아 OCR, 관계 해석, 실제 크기 2D DXF 생성을 실험하는 포트폴리오 프로젝트입니다.

## VS Code 환경

1. 이 폴더를 VS Code로 엽니다.
2. `Ctrl+Shift+P`를 누릅니다.
3. `Python: Select Interpreter`를 선택합니다.
4. `.venv\\Scripts\\python.exe`를 선택합니다.

## 실행 환경 확인

```powershell
python --version
python -c "import cv2, ezdxf; print('환경 준비 완료')"
```

## 첫 OCR 실행

```powershell
python 01_ocr.py
```

결과는 `outputs/ocr_sample_1`에 저장됩니다.

## VLM 관계 해석

### API 키 없이 Ollama 사용

Ollama 설치 후 모델을 한 번 내려받습니다.

```powershell
ollama pull qwen3-vl:4b
python 02_vlm_relations.py
```

## 실제 크기 DXF 생성

VLM이 해석한 치수를 이용해 mm 단위 2D CAD 파일을 만듭니다.

```powershell
python 03_generate_dxf.py
```

생성 파일:

```text
outputs\dxf_sample_1\reconstructed_part.dxf
```

## Sample 3 주 투상도 DXF

```powershell
python 04_generate_sample3_dxf.py
```

생성 파일은 `outputs\dxf_sample_3\reconstructed_main_view.dxf`입니다.

## 전체 도면을 투상도별로 분리해 OCR

형상 연결 영역으로 투상도를 자동 검출하고, 등각도와 표제란을 제외한 뒤
각 투상도를 확대하여 정방향/90도 회전 OCR을 실행합니다.

```powershell
python 05_split_views_ocr.py --image "도면이미지.png" --output-dir outputs\split_result --scale 3
```

주요 결과는 `detected_views.png`, `views.json`, 각 `view_*` 폴더에 저장됩니다.

정방향/회전 OCR 좌표를 합치고 가까운 치수 조각을 그룹화합니다.

```powershell
python 06_merge_view_ocr.py --views-json outputs\split_result\views.json
```

각 투상도 폴더에 `ocr_fused.json`, `ocr_fused.png`가 생성됩니다.

치수 그룹을 작은 배치로 나누어 로컬 Ollama가 투상도별로 해석합니다.

```powershell
python 07_analyze_views_vlm.py --views-json outputs\split_result\views.json
```

통합 결과는 `all_view_relations.json`에 저장됩니다.

## 웹앱 실행

```powershell
streamlit run streamlit_app.py
```

첫 버전은 도면 업로드, 레이아웃 자동 검출, AI 박스 이동·리사이즈·추가·삭제,
영역 종류 변경, 확인 상태와 JSON 저장을 지원합니다.

`.env`에는 다음 값을 추가합니다.

```text
VLM_PROVIDER=ollama
OLLAMA_VLM_MODEL=qwen3-vl:4b
```

### OpenAI API 사용

API 호출 없이 요청 내용을 먼저 확인할 수 있습니다.

```powershell
python 02_vlm_relations.py --dry-run
```

실제 호출 시 프로젝트 루트의 `.env.example`을 복사해 `.env` 파일을 만들고,
본인의 API 키를 입력합니다. `.env`는 Git에서 제외됩니다.

```text
OPENAI_API_KEY=본인의_API_키
OPENAI_VLM_MODEL=gpt-5.6-luna
```

그다음 실행합니다.

```powershell
python 02_vlm_relations.py
```

입력으로 사용할 첫 도면:

```text
C:\Users\Win11Pro\Downloads\omnimech_samples\sample_data\1\drawing_bitmap\1_drawing_bitmap.png
```
