from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

# Keep PaddleX temporary/cache files inside the project so the script also works
# in restricted terminals and does not depend on a writable user home folder.
os.environ.setdefault(
    "PADDLE_PDX_CACHE_HOME", str(Path(__file__).parent / ".cache" / "paddlex")
)

from paddleocr import PaddleOCR


DEFAULT_IMAGE = Path(
    r"C:\Users\Win11Pro\Downloads\omnimech_samples\sample_data\1"
    r"\drawing_bitmap\1_drawing_bitmap.png"
)

# OmniMech sample 1의 왼쪽 주 투상도와 주변 치수 영역입니다.
# 좌표 형식: x1, y1, x2, y2
DEFAULT_ROI = (430, 290, 1340, 1210)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PaddleOCR on the main view of OmniMech sample 1."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ocr_sample_1"))
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Crop rectangle in source-image pixels; overrides the sample-1 ROI.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Upscale the selected region before OCR (for example: 3).",
    )
    parser.add_argument(
        "--full-image",
        action="store_true",
        help="Run OCR on the full drawing instead of the predefined main-view crop.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = text.strip().replace("⌀", "Ø").replace("φ", "Ø")
    text = re.sub(r"\s+", " ", text)
    return text


def as_list(value):
    return value.tolist() if hasattr(value, "tolist") else value


def extract_result(result) -> list[dict]:
    """Normalize PaddleOCR 3.x result objects into a small JSON schema."""
    payload = getattr(result, "json", result)
    if callable(payload):
        payload = payload()
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, dict) and "res" in payload:
        payload = payload["res"]

    texts = payload.get("rec_texts", [])
    scores = payload.get("rec_scores", [])
    polygons = payload.get("rec_polys", payload.get("dt_polys", []))

    records = []
    for index, text in enumerate(texts):
        polygon = as_list(polygons[index]) if index < len(polygons) else []
        score = float(scores[index]) if index < len(scores) else None
        records.append(
            {
                "id": f"text_{index + 1}",
                "text": normalize_text(str(text)),
                "confidence": score,
                "polygon": polygon,
            }
        )
    return records


def is_dimension_candidate(text: str) -> bool:
    compact = text.replace(" ", "")
    return bool(re.search(r"\d", compact)) and bool(
        re.fullmatch(r"[ØRrMm0-9.+\-±°/xX]+", compact)
    )


def draw_records(image, records: list[dict]):
    annotated = image.copy()
    for record in records:
        polygon = record["polygon"]
        if not polygon:
            continue
        points = np.array(polygon, dtype="int32").reshape((-1, 1, 2))
        color = (0, 0, 255) if record["is_dimension_candidate"] else (0, 160, 0)
        cv2.polylines(annotated, [points], True, color, 2)
        x, y = points[0, 0]
        cv2.putText(
            annotated,
            record["id"],
            (int(x), max(20, int(y) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def main() -> int:
    args = parse_args()
    source = args.image.expanduser().resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(source))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {source}")

    if args.full_image:
        working = image
        roi = None
    else:
        selected_roi = tuple(args.roi) if args.roi else DEFAULT_ROI
        x1, y1, x2, y2 = selected_roi
        working = image[y1:y2, x1:x2].copy()
        roi = list(selected_roi)

    if args.scale <= 0:
        raise ValueError("--scale must be greater than zero")
    if args.scale != 1.0:
        working = cv2.resize(
            working,
            None,
            fx=args.scale,
            fy=args.scale,
            interpolation=cv2.INTER_CUBIC,
        )

    crop_path = output_dir / "input_region.png"
    cv2.imwrite(str(crop_path), working)

    ocr = PaddleOCR(
        lang="en",
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    predictions = ocr.predict(str(crop_path))

    records: list[dict] = []
    for prediction in predictions:
        records.extend(extract_result(prediction))

    for record in records:
        record["is_dimension_candidate"] = is_dimension_candidate(record["text"])

    payload = {
        "source_image": str(source),
        "roi_xyxy": roi,
        "ocr_scale": args.scale,
        "texts": records,
        "dimension_candidates": [
            record for record in records if record["is_dimension_candidate"]
        ],
    }

    json_path = output_dir / "ocr_results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    annotated = draw_records(working, records)
    annotated_path = output_dir / "ocr_overlay.png"
    cv2.imwrite(str(annotated_path), annotated)

    print(f"Input region: {crop_path}")
    print(f"OCR JSON: {json_path}")
    print(f"OCR overlay: {annotated_path}")
    print("Dimension candidates:")
    for record in payload["dimension_candidates"]:
        score = record["confidence"]
        score_text = f"{score:.3f}" if score is not None else "n/a"
        print(f"- {record['id']}: {record['text']} (confidence={score_text})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
