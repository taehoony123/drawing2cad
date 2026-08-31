from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault(
    "PADDLE_PDX_CACHE_HOME", str(Path(__file__).parent / ".cache_split" / "paddlex")
)

from paddleocr import PaddleOCR

_ocr_spec = importlib.util.spec_from_file_location(
    "ocr_stage", Path(__file__).with_name("01_ocr.py")
)
if _ocr_spec is None or _ocr_spec.loader is None:
    raise RuntimeError("Cannot load 01_ocr.py")
_ocr_stage = importlib.util.module_from_spec(_ocr_spec)
_ocr_spec.loader.exec_module(_ocr_stage)
draw_records = _ocr_stage.draw_records
extract_result = _ocr_stage.extract_result
is_dimension_candidate = _ocr_stage.is_dimension_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect orthographic-view regions and run OCR per enlarged region."
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--scale", type=float, default=3.0)
    parser.add_argument("--detect-only", action="store_true")
    return parser.parse_args()


def merge_boxes(boxes: list[tuple[int, int, int, int]], gap: int = 18):
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        result = []
        while boxes:
            x1, y1, x2, y2 = boxes.pop()
            merged = False
            for index, (a1, b1, a2, b2) in enumerate(boxes):
                overlaps = not (
                    x2 + gap < a1
                    or a2 + gap < x1
                    or y2 + gap < b1
                    or b2 + gap < y1
                )
                if overlaps:
                    boxes[index] = (
                        min(x1, a1), min(y1, b1), max(x2, a2), max(y2, b2)
                    )
                    merged = True
                    changed = True
                    break
            if not merged:
                result.append((x1, y1, x2, y2))
        boxes = result
    return boxes


def diagonal_ratio(mask: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    crop = mask[y1:y2, x1:x2]
    lines = cv2.HoughLinesP(
        crop, 1, np.pi / 180, threshold=28, minLineLength=28, maxLineGap=7
    )
    if lines is None:
        return 0.0
    diagonal = 0
    total = 0
    for x3, y3, x4, y4 in lines[:, 0]:
        angle = abs(math.degrees(math.atan2(y4 - y3, x4 - x3))) % 180
        axis_distance = min(angle, abs(90 - angle), abs(180 - angle))
        diagonal += axis_distance > 12
        total += 1
    return diagonal / total if total else 0.0


def detect_views(image: np.ndarray) -> list[dict]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Geometry is predominantly black; blue dimension graphics are deliberately
    # excluded so that neighboring views are not joined by dimension lines.
    black = ((gray < 165) & (hsv[:, :, 1] < 85)).astype("uint8") * 255
    black[int(height * 0.79) :, :] = 0  # title block / notes band
    margin_x, margin_y = int(width * 0.035), int(height * 0.035)
    black[:margin_y, :] = 0
    black[:, :margin_x] = 0
    black[:, width - margin_x :] = 0

    connected = cv2.dilate(black, np.ones((5, 5), np.uint8), iterations=1)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 45 or h < 45 or w * h < 4000:
            continue
        if w > width * 0.72 or h > height * 0.72:
            continue
        boxes.append((x, y, x + w, y + h))

    boxes = merge_boxes(boxes, gap=max(10, int(min(width, height) * 0.012)))
    views = []
    for box in sorted(boxes, key=lambda b: (b[1], b[0])):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if w < 55 or h < 55:
            continue
        ratio = diagonal_ratio(black, box)
        cx = (x1 + x2) / 2 / width
        likely_iso = ratio > 0.34 and cx > 0.68
        views.append(
            {
                "geometry_bbox": [x1, y1, x2, y2],
                "diagonal_line_ratio": round(ratio, 3),
                "classification": "isometric_excluded" if likely_iso else "orthographic",
            }
        )
    return views


def expanded_box(box, shape, x_factor=0.55, y_factor=0.42):
    height, width = shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = max(65, int(w * x_factor)), max(55, int(h * y_factor))
    drawing_bottom = int(height * 0.79)
    return [
        max(0, x1 - px),
        max(0, y1 - py),
        min(width, x2 + px),
        min(drawing_bottom, y2 + py),
    ]


def run_ocr(ocr, image: np.ndarray) -> list[dict]:
    predictions = ocr.predict(image)
    records = []
    for prediction in predictions:
        records.extend(extract_result(prediction))
    for record in records:
        record["is_dimension_candidate"] = is_dimension_candidate(record["text"])
    return records


def main() -> int:
    args = parse_args()
    image = cv2.imread(str(args.image.resolve()))
    if image is None:
        raise FileNotFoundError(args.image)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    views = detect_views(image)
    preview = image.copy()
    colors = {"orthographic": (0, 180, 0), "isometric_excluded": (0, 140, 255)}
    for index, view in enumerate(views, start=1):
        view["id"] = f"view_{index:02d}"
        view["ocr_bbox"] = expanded_box(view["geometry_bbox"], image.shape)
        x1, y1, x2, y2 = view["geometry_bbox"]
        color = colors[view["classification"]]
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 4)
        cv2.putText(preview, f"{view['id']} {view['classification']}", (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imwrite(str(args.output_dir / "detected_views.png"), preview)
    if args.detect_only:
        (args.output_dir / "views.json").write_text(json.dumps({"views": views}, indent=2), encoding="utf-8")
        print(f"Detected views: {len(views)}")
        return 0

    ocr = PaddleOCR(
        lang="en",
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    for view in views:
        if view["classification"] != "orthographic":
            continue
        x1, y1, x2, y2 = view["ocr_bbox"]
        crop = image[y1:y2, x1:x2]
        enlarged = cv2.resize(crop, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
        view_dir = args.output_dir / view["id"]
        view_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(view_dir / "input.png"), enlarged)

        normal = run_ocr(ocr, enlarged)
        rotated_image = cv2.rotate(enlarged, cv2.ROTATE_90_CLOCKWISE)
        rotated = run_ocr(ocr, rotated_image)
        cv2.imwrite(str(view_dir / "ocr_normal.png"), draw_records(enlarged, normal))
        cv2.imwrite(str(view_dir / "ocr_rotated.png"), draw_records(rotated_image, rotated))
        view["ocr"] = {"normal": normal, "rotated_90_clockwise": rotated}

    (args.output_dir / "views.json").write_text(
        json.dumps({"source_image": str(args.image.resolve()), "views": views}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Detected views: {len(views)}")
    print(f"Result: {(args.output_dir / 'views.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
