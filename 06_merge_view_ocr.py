from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Map rotated OCR to original view coordinates and fuse duplicates."
    )
    parser.add_argument(
        "--views-json", type=Path, default=Path("outputs/split_sample_2/views.json")
    )
    return parser.parse_args()


def polygon_box(polygon: list[list[float]]) -> tuple[float, float, float, float]:
    points = np.asarray(polygon, dtype=float)
    return (
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    )


def inverse_clockwise_polygon(polygon, normal_height: int):
    # OpenCV 90-degree clockwise mapping is (x, y) -> (H-1-y, x).
    # This is its inverse: (xr, yr) -> (yr, H-1-xr).
    return [[float(y), float(normal_height - 1 - x)] for x, y in polygon]


def intersection_over_union(a, b) -> float:
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    ix1, iy1, ix2, iy2 = max(x1, u1), max(y1, v1), min(x2, u2), min(y2, v2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - intersection
    return intersection / union if union > 0 else 0.0


def center_and_size(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def fuse_records(normal: list[dict], rotated: list[dict], normal_height: int):
    records = []
    for item in normal:
        record = dict(item)
        record["source"] = "normal"
        records.append(record)
    for item in rotated:
        record = dict(item)
        record["polygon"] = inverse_clockwise_polygon(record["polygon"], normal_height)
        record["source"] = "rotated_90_clockwise"
        records.append(record)

    fused: list[dict] = []
    for record in sorted(records, key=lambda r: float(r.get("confidence") or 0), reverse=True):
        if not record.get("polygon"):
            continue
        box = polygon_box(record["polygon"])
        match = None
        for existing in fused:
            existing_box = polygon_box(existing["polygon"])
            cx, cy, w, h = center_and_size(box)
            ex, ey, ew, eh = center_and_size(existing_box)
            distance = math.hypot(cx - ex, cy - ey)
            same_place = intersection_over_union(box, existing_box) > 0.28 or distance < 0.35 * max(h, eh, 1)
            if same_place:
                match = existing
                break
        if match is None:
            item = dict(record)
            item["alternatives"] = []
            fused.append(item)
        else:
            alternative = {
                "text": record["text"],
                "confidence": record.get("confidence"),
                "source": record["source"],
            }
            if record["text"] != match["text"] and alternative not in match["alternatives"]:
                match["alternatives"].append(alternative)

    for index, record in enumerate(sorted(fused, key=lambda r: (polygon_box(r["polygon"])[1], polygon_box(r["polygon"])[0])), start=1):
        record["id"] = f"token_{index:03d}"
    return fused


def has_digit(text: str) -> bool:
    return bool(re.search(r"\d", text))


def group_dimension_tokens(records: list[dict]) -> list[dict]:
    candidates = [record for record in records if has_digit(record["text"])]
    if not candidates:
        return []
    heights = [polygon_box(item["polygon"])[3] - polygon_box(item["polygon"])[1] for item in candidates]
    typical_height = max(8.0, float(np.median(heights)))
    # Keep stacked tolerance fragments together without allowing a chain of
    # neighboring, independent dimensions to collapse into one giant group.
    threshold = typical_height * 0.9

    unvisited = set(range(len(candidates)))
    groups = []
    while unvisited:
        seed = unvisited.pop()
        component = {seed}
        frontier = [seed]
        while frontier:
            current = frontier.pop()
            a = polygon_box(candidates[current]["polygon"])
            acx, acy, aw, ah = center_and_size(a)
            linked = []
            for other in unvisited:
                b = polygon_box(candidates[other]["polygon"])
                bcx, bcy, bw, bh = center_and_size(b)
                dx = max(0.0, abs(acx - bcx) - (aw + bw) / 2)
                dy = max(0.0, abs(acy - bcy) - (ah + bh) / 2)
                if math.hypot(dx, dy) <= threshold:
                    linked.append(other)
            for other in linked:
                unvisited.remove(other)
                component.add(other)
                frontier.append(other)
        members = [candidates[index] for index in component]
        x1 = min(polygon_box(item["polygon"])[0] for item in members)
        y1 = min(polygon_box(item["polygon"])[1] for item in members)
        x2 = max(polygon_box(item["polygon"])[2] for item in members)
        y2 = max(polygon_box(item["polygon"])[3] for item in members)
        groups.append(
            {
                "id": "",
                "bbox": [x1, y1, x2, y2],
                "token_ids": [item["id"] for item in members],
                "texts": [item["text"] for item in members],
            }
        )
    for index, group in enumerate(sorted(groups, key=lambda g: (g["bbox"][1], g["bbox"][0])), start=1):
        group["id"] = f"dimension_group_{index:03d}"
    return groups


def draw_fused(image: np.ndarray, records: list[dict], groups: list[dict]):
    result = image.copy()
    for record in records:
        points = np.asarray(record["polygon"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(result, [points], True, (180, 0, 180), 2)
        x, y = points[0, 0]
        cv2.putText(result, record["id"], (int(x), max(20, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 0, 180), 1)
    for group in groups:
        x1, y1, x2, y2 = [int(value) for value in group["bbox"]]
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 140, 255), 3)
        cv2.putText(result, group["id"], (x1, max(24, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
    return result


def main() -> int:
    args = parse_args()
    payload = json.loads(args.views_json.read_text(encoding="utf-8"))
    root = args.views_json.parent
    for view in payload["views"]:
        if view["classification"] != "orthographic" or "ocr" not in view:
            continue
        image_path = root / view["id"] / "input.png"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        fused = fuse_records(
            view["ocr"]["normal"],
            view["ocr"]["rotated_90_clockwise"],
            image.shape[0],
        )
        groups = group_dimension_tokens(fused)
        result = {"view_id": view["id"], "tokens": fused, "dimension_groups": groups}
        view_dir = root / view["id"]
        (view_dir / "ocr_fused.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        cv2.imwrite(str(view_dir / "ocr_fused.png"), draw_fused(image, fused, groups))
        view["fused_ocr"] = {
            "json": str((view_dir / "ocr_fused.json").resolve()),
            "token_count": len(fused),
            "dimension_group_count": len(groups),
        }

    args.views_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Merged OCR: {args.views_json.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
