from __future__ import annotations

import hashlib
import base64
import importlib.util
import io
import json
import math
import os
import re
import socket
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import pandas as pd
import pymupdf
import streamlit as st
import streamlit.elements.image as legacy_streamlit_image
from PIL import Image, ImageDraw
from streamlit.elements.lib.image_utils import image_to_url as current_image_to_url
from streamlit.elements.lib.layout_utils import LayoutConfig
from streamlit_drawable_canvas import st_canvas


# streamlit-drawable-canvas 0.9.3 still calls Streamlit's pre-1.60 image helper.
# Keep the community component isolated behind this compatibility adapter so
# the app can run on the current Streamlit without modifying site-packages.
if not hasattr(legacy_streamlit_image, "image_to_url"):
    def _legacy_image_to_url(image, width, clamp, channels, output_format, image_id):
        return current_image_to_url(
            image,
            LayoutConfig(width=width),
            clamp,
            channels,
            output_format,
            image_id,
        )

    legacy_streamlit_image.image_to_url = _legacy_image_to_url


BOX_DELETE_HTML = """
<div class="box-delete-toolbar">
  <span id="selection-label">이미지에서 지울 박스를 클릭하세요.</span>
  <button id="delete-button" type="button" disabled>🗑 선택 박스 삭제</button>
</div>
<div id="drawing-wrap"><svg id="drawing-svg" role="img"></svg></div>
"""

BOX_DELETE_CSS = """
.box-delete-toolbar { display:flex; align-items:center; justify-content:space-between;
  gap:12px; margin-bottom:8px; color:var(--st-text-color); font-size:14px; }
#delete-button { border:1px solid #DC2626; border-radius:8px; padding:7px 12px;
  background:#DC2626; color:white; font-weight:700; cursor:pointer; }
#delete-button:disabled { opacity:.4; cursor:not-allowed; }
#drawing-wrap { width:100%; overflow:hidden; border:1px solid rgba(100,116,139,.35);
  border-radius:8px; background:white; }
#drawing-svg { display:block; width:100%; height:auto; touch-action:manipulation; }
.layout-box { cursor:pointer; vector-effect:non-scaling-stroke; }
.layout-box:hover { stroke-width:5; }
.layout-box.selected { stroke:#EF4444 !important; stroke-width:6; stroke-dasharray:10 6; }
"""

BOX_DELETE_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const svg = parentElement.querySelector("#drawing-svg")
  const button = parentElement.querySelector("#delete-button")
  const label = parentElement.querySelector("#selection-label")
  if (!svg || !button || !label) return

  const ns = "http://www.w3.org/2000/svg"
  const width = data.width || 1
  const height = data.height || 1
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`)
  svg.replaceChildren()

  const image = document.createElementNS(ns, "image")
  image.setAttribute("href", data.image_url)
  image.setAttribute("width", width)
  image.setAttribute("height", height)
  svg.appendChild(image)

  let selectedId = null
  const layouts = [...(data.layouts || [])].sort((a, b) => {
    const aa = (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1])
    const ba = (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])
    return ba - aa
  })
  layouts.forEach((layout) => {
    const [x1, y1, x2, y2] = layout.bbox
    const rect = document.createElementNS(ns, "rect")
    rect.setAttribute("x", x1)
    rect.setAttribute("y", y1)
    rect.setAttribute("width", Math.max(1, x2 - x1))
    rect.setAttribute("height", Math.max(1, y2 - y1))
    rect.setAttribute("fill", `${layout.color}18`)
    rect.setAttribute("stroke", layout.color)
    rect.setAttribute("stroke-width", "3")
    rect.setAttribute("class", "layout-box")
    rect.onclick = (event) => {
      event.stopPropagation()
      svg.querySelectorAll(".layout-box").forEach((item) => item.classList.remove("selected"))
      rect.classList.add("selected")
      selectedId = layout.id
      label.textContent = `${layout.id} · ${layout.type}`
      button.disabled = false
    }
    svg.appendChild(rect)
  })
  svg.onclick = () => {
    svg.querySelectorAll(".layout-box").forEach((item) => item.classList.remove("selected"))
    selectedId = null
    label.textContent = "이미지에서 지울 박스를 클릭하세요."
    button.disabled = true
  }
  button.onclick = () => {
    if (selectedId) setTriggerValue("deleted_id", selectedId)
  }
}
"""

BOX_DELETE_COMPONENT = st.components.v2.component(
    "drawing_box_delete",
    html=BOX_DELETE_HTML,
    css=BOX_DELETE_CSS,
    js=BOX_DELETE_JS,
)


ROOT = Path(__file__).parent
# Models downloaded by a Codex sandbox process can carry an ACL that the
# user's VS Code/Streamlit process cannot read. Use a separate cache that is
# populated by the actual app process, so file ownership stays consistent.
USER_OCR_CACHE = ROOT / ".user_ocr_cache"
USER_OCR_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["PADDLE_PDX_CACHE_HOME"] = str(USER_OCR_CACHE)
os.environ.pop("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", None)
LAYOUT_TYPES = [
    "정면도",
    "평면도",
    "측면도",
    "단면도",
    "상세도",
    "등각도",
    "표제란",
    "기술 요구사항",
    "치수/주석 영역",
    "일반 주석",
    "미분류",
    "제외",
]
CLASS_COLORS = {
    "정면도": "#2563EB",
    "평면도": "#2563EB",
    "측면도": "#2563EB",
    "단면도": "#7C3AED",
    "상세도": "#0891B2",
    "등각도": "#F59E0B",
    "표제란": "#64748B",
    "기술 요구사항": "#0F766E",
    "치수/주석 영역": "#DB2777",
    "일반 주석": "#475569",
    "미분류": "#DC2626",
    "제외": "#94A3B8",
}
OCR_EXCLUDED_LAYOUT_TYPES = {"제외", "등각도"}


def load_splitter():
    spec = importlib.util.spec_from_file_location(
        "view_splitter", ROOT / "05_split_views_ocr.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("05_split_views_ocr.py를 불러올 수 없습니다.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.detect_views


DETECT_VIEWS = load_splitter()


@st.cache_resource(show_spinner=False)
def get_ocr_engine():
    from paddleocr import PaddleOCR

    model_root = USER_OCR_CACHE / "official_models"
    detection_model = model_root / "PP-OCRv6_medium_det"
    recognition_model = model_root / "PP-OCRv6_medium_rec"
    common_options = {
        "enable_mkldnn": False,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
    }
    try:
        local_models_ready = (
            (detection_model / "inference.yml").is_file()
            and (recognition_model / "inference.yml").is_file()
        )
    except PermissionError:
        local_models_ready = False
    if local_models_ready:
        return PaddleOCR(
            text_detection_model_dir=str(detection_model),
            text_recognition_model_dir=str(recognition_model),
            **common_options,
        )
    # First run: PaddleOCR downloads both models into USER_OCR_CACHE using the
    # same Windows account that launched Streamlit.
    return PaddleOCR(lang="en", **common_options)


def normalize_ocr_prediction(result) -> list[dict]:
    payload = getattr(result, "json", result)
    if callable(payload):
        payload = payload()
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, dict) and "res" in payload:
        payload = payload["res"]
    if not isinstance(payload, dict):
        return []
    texts = payload.get("rec_texts", [])
    scores = payload.get("rec_scores", [])
    polygons = payload.get("rec_polys", payload.get("dt_polys", []))
    records = []
    for index, text in enumerate(texts):
        polygon = polygons[index] if index < len(polygons) else []
        if hasattr(polygon, "tolist"):
            polygon = polygon.tolist()
        normalized = re.sub(r"\s+", " ", str(text).strip()).replace("φ", "Ø")
        compact = normalized.replace(" ", "")
        is_dimension = (
            compact not in {"0", "O", "o", "〇", "○"}
            and bool(re.search(r"\d", compact))
            and bool(re.fullmatch(r"[Ø⌀RrMmHh0-9.+\-±°/xX×,:()]+", compact))
        )
        records.append(
            {
                "id": f"text_{index + 1:03d}",
                "text": normalized,
                "confidence": float(scores[index]) if index < len(scores) else None,
                "is_dimension_candidate": is_dimension,
                "polygon": polygon,
            }
        )
    return records


def filter_ocr_false_positives(records: list[dict]) -> tuple[list[dict], list[dict]]:
    accepted = []
    rejected = []
    for record in records:
        compact = str(record.get("text", "")).strip().replace(" ", "")
        # Circular/elliptical holes are frequently recognized as a very
        # confident single zero or letter O. A standalone glyph carries no
        # usable dimension information, so keep it only in the rejected audit.
        if compact in {"0", "O", "o", "〇", "○"}:
            rejected.append({**record, "rejection_reason": "홀 윤곽을 단독 0/O로 오인"})
        else:
            accepted.append(record)
    return accepted, rejected


def record_box(record: dict) -> tuple[float, float, float, float] | None:
    polygon = record.get("polygon") or []
    if len(polygon) < 2:
        return None
    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def propose_tolerance_groups(records: list[dict]) -> list[dict]:
    tolerance_pattern = r"[+\-±]\d+(?:\.\d+)?"
    tolerance_only = []
    bases = []
    for record in records:
        compact = str(record.get("text", "")).replace(" ", "")
        box = record_box(record)
        if box is None:
            continue
        if re.fullmatch(tolerance_pattern, compact):
            tolerance_only.append((record, compact, box))
            continue
        nominal_match = re.match(r"^([Ø⌀ΦφRrMm]?\d+(?:\.\d+)?)(.*)$", compact)
        if nominal_match:
            embedded = re.findall(tolerance_pattern, nominal_match.group(2))
            nominal = nominal_match.group(1)
            if nominal[:1] in {"Ø", "Φ", "φ"}:
                nominal = "⌀" + nominal[1:]
            bases.append((record, nominal, embedded, box))

    assignments: dict[str, list[tuple[dict, str, tuple[float, float, float, float]]]] = {
        base[0]["id"]: [] for base in bases
    }
    for tolerance_record, tolerance_text, tolerance_box in tolerance_only:
        tx1, ty1, tx2, ty2 = tolerance_box
        tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
        best_base = None
        best_score = float("inf")
        for base_record, _nominal, _embedded, base_box in bases:
            bx1, by1, bx2, by2 = base_box
            bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
            bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2
            horizontally_near = bx1 - 0.25 * bw <= tcx <= bx2 + 0.80 * bw
            vertically_near = abs(tcy - bcy) <= max(2.5 * bh, 2.5 * (ty2 - ty1))
            if not horizontally_near or not vertically_near:
                continue
            score = abs(tcx - bcx) / bw + abs(tcy - bcy) / bh
            if score < best_score:
                best_score = score
                best_base = base_record["id"]
        if best_base:
            assignments[best_base].append(
                (tolerance_record, tolerance_text, tolerance_box)
            )

    proposals = []
    for base_record, nominal, embedded, base_box in bases:
        nearby = assignments[base_record["id"]]
        if not nearby:
            continue
        base_center_y = (base_box[1] + base_box[3]) / 2
        tolerance_items = [
            {
                "id": item[0]["id"],
                "text": item[1],
                "center_y": (item[2][1] + item[2][3]) / 2,
            }
            for item in nearby
        ]
        tolerance_items.extend(
            {
                "id": base_record["id"],
                "text": text,
                "center_y": base_center_y,
            }
            for text in embedded
        )
        symmetric = next(
            (item for item in tolerance_items if item["text"].startswith("±")),
            None,
        )
        if symmetric:
            merged_text = f"{nominal} {symmetric['text']}"
        elif len(tolerance_items) >= 2:
            ordered = sorted(tolerance_items, key=lambda item: item["center_y"])
            upper, lower = ordered[0], ordered[-1]
            merged_text = f"{nominal} {upper['text']}/{lower['text']}"
        else:
            merged_text = f"{nominal} {tolerance_items[0]['text']}"
        source_ids = sorted({base_record["id"]} | {item["id"] for item in tolerance_items})
        proposals.append(
            {
                "group_id": "tol_" + "_".join(source_ids),
                "approved": False,
                "merged_text": merged_text,
                "nominal_text": nominal,
                "source_text_ids": source_ids,
            }
        )
    return proposals


TITLE_FIELDS = {
    "表面处理": ("surface_treatment", "표면처리", "manufacturing"),
    "零件名称": ("part_name", "부품명", "identity"),
    "零件编号": ("part_number", "부품번호", "identity"),
    "图号": ("drawing_number", "도면번호", "identity"),
    "材料": ("material", "재질", "manufacturing"),
    "数量": ("quantity", "수량", "manufacturing"),
    "比例": ("scale", "축척", "cad_setting"),
    "重量": ("weight", "중량", "manufacturing"),
    "设计": ("designer", "설계자", "administrative"),
    "校核": ("checker", "검토자", "administrative"),
    "主管设计": ("chief_designer", "주관 설계자", "administrative"),
    "审核": ("reviewer", "심사자", "administrative"),
    "批准": ("approver", "승인자", "administrative"),
    "工艺": ("process_owner", "공정 담당", "administrative"),
    "MAT'L": ("material", "재질", "manufacturing"),
    "MATERIAL": ("material", "재질", "manufacturing"),
    "Q'YT": ("quantity", "수량", "manufacturing"),
    "QTY": ("quantity", "수량", "manufacturing"),
    "SCALE": ("scale", "축척", "cad_setting"),
    "UNITS": ("unit", "단위", "cad_setting"),
    "FINISH": ("surface_treatment", "표면처리", "manufacturing"),
    "DWG NO": ("drawing_number", "도면번호", "identity"),
}


def extract_title_metadata_rules(records: list[dict]) -> list[dict]:
    extracted: dict[str, dict] = {}

    def add(field: str, label: str, value: str, category: str, source_ids: list[str]):
        if value and field not in extracted:
            extracted[field] = {
                "field": field,
                "label": label,
                "value": value.strip(),
                "category": category,
                "source_text_ids": ", ".join(source_ids),
                "confirmed": False,
            }

    for record in records:
        text = str(record.get("text", "")).strip()
        upper = text.upper()
        if "DIMENSIONS ARE IN MM" in upper:
            add("unit", "단위", "mm", "cad_setting", [record["id"]])
        scale_match = re.fullmatch(r"\s*(\d+)\s*:\s*(\d+)\s*", text)
        if scale_match:
            add("scale", "축척", f"{scale_match.group(1)}:{scale_match.group(2)}", "cad_setting", [record["id"]])
        date_match = re.search(r"(20\d{2})\s*[年/.-]\s*(\d{1,2})\s*[月/.-]\s*(\d{1,2})", text)
        if date_match:
            add(
                "date", "날짜",
                f"{int(date_match.group(1)):04d}-{int(date_match.group(2)):02d}-{int(date_match.group(3)):02d}",
                "administrative", [record["id"]],
            )
        if "TWO PLACE DECIMAL" in upper:
            tolerance = re.search(r"[±+\-]?\d+(?:\.\d+)?", text)
            if tolerance:
                add("general_tolerance_2_place", "소수점 2자리 일반공차", tolerance.group(), "general_tolerance", [record["id"]])
        if "THREE PLACE DECIMAL" in upper:
            tolerance = re.search(r"[±+\-]?\d+(?:\.\d+)?", text)
            if tolerance:
                add("general_tolerance_3_place", "소수점 3자리 일반공차", tolerance.group(), "general_tolerance", [record["id"]])
        if "ANGULAR" in upper:
            tolerance = re.search(r"[±+\-]?\d+(?:\.\d+)?°", text)
            if tolerance:
                add("general_tolerance_angle", "각도 일반공차", tolerance.group(), "general_tolerance", [record["id"]])
        compact = re.sub(r"\s+", "", text).upper()
        tolerance_match = re.fullmatch(r"(X\.|\.X|\.XX|\.XXX)(±[0-9.]+)", compact)
        if tolerance_match:
            places = {"X.": "0", ".X": "1", ".XX": "2", ".XXX": "3"}[tolerance_match.group(1)]
            add(
                f"general_tolerance_{places}_place",
                f"소수점 {places}자리 일반공차",
                tolerance_match.group(2),
                "general_tolerance",
                [record["id"]],
            )
        angle_match = re.fullmatch(r"(X\.?°|\.X°|\.XX°|\.XXX°)(±[0-9.]+°)", compact)
        if angle_match:
            prefix = angle_match.group(1)
            places = "0" if prefix.startswith("X") else str(prefix.count("X"))
            add(
                f"general_tolerance_angle_{places}_place",
                f"각도 소수점 {places}자리 일반공차",
                angle_match.group(2),
                "general_tolerance",
                [record["id"]],
            )
        if re.fullmatch(r"MM", compact):
            add("unit", "단위", "mm", "cad_setting", [record["id"]])
        if re.fullmatch(r"S\d{2,3}C", compact):
            add("material", "재질", text, "manufacturing", [record["id"]])
        finish_match = re.search(r"(?:FINISH\s*[:：]?|表面处理\s*[:：]?)(.+)", text, re.IGNORECASE)
        if finish_match and finish_match.group(1).strip():
            add("surface_treatment", "표면처리", finish_match.group(1).strip(), "manufacturing", [record["id"]])
        quantity_match = re.search(r"(?:Q['’]?YT|QTY|数量)\s*[:：]?\s*(\d+)", text, re.IGNORECASE)
        if quantity_match:
            add("quantity", "수량", quantity_match.group(1), "manufacturing", [record["id"]])
        drawing_match = re.search(r"(?:DWG\s*NO\.?|图号)\s*[:：]?\s*(.+)", text, re.IGNORECASE)
        if drawing_match and drawing_match.group(1).strip():
            add("drawing_number", "도면번호", drawing_match.group(1).strip(), "identity", [record["id"]])
        if re.search(r"C\s*0\.5", text, re.IGNORECASE):
            add("unspecified_chamfer", "미지정 모따기", "C0.5", "manufacturing", [record["id"]])
        if re.search(r"R\s*0\.5", text, re.IGNORECASE):
            add("unspecified_fillet", "미지정 모서리 반지름", "R0.5", "manufacturing", [record["id"]])
        geometric_match = re.search(r"GB\s*/?\s*T\s*1184\s*[-—]\s*H", text, re.IGNORECASE)
        if geometric_match:
            add(
                "unspecified_geometric_tolerance",
                "미지정 형상공차",
                "GB/T 1184-H",
                "general_tolerance",
                [record["id"]],
            )

    label_records = []
    for record in records:
        text = str(record.get("text", "")).strip()
        upper_text = text.upper()
        for title_label, field_info in TITLE_FIELDS.items():
            comparable = upper_text if title_label.isascii() else text
            lookup = title_label.upper() if title_label.isascii() else title_label
            if lookup in comparable:
                label_records.append((record, title_label, field_info))
                remainder = comparable.split(lookup, 1)[1].strip(" .:：")
                if remainder:
                    add(field_info[0], field_info[1], remainder, field_info[2], [record["id"]])
                break

    label_ids = {item[0]["id"] for item in label_records}
    for label_record, _chinese_label, field_info in label_records:
        if field_info[0] in extracted:
            continue
        label_box = record_box(label_record)
        if label_box is None:
            continue
        lx1, ly1, lx2, ly2 = label_box
        lh = max(1.0, ly2 - ly1)
        lcy = (ly1 + ly2) / 2
        candidates = []
        for candidate in records:
            if candidate["id"] in label_ids:
                continue
            value = str(candidate.get("text", "")).strip()
            if re.fullmatch(r"[+\-±]\d+(?:\.\d+)?(?:THRU)?", value, re.IGNORECASE):
                continue
            candidate_box = record_box(candidate)
            if candidate_box is None:
                continue
            cx1, cy1, cx2, cy2 = candidate_box
            ccy = (cy1 + cy2) / 2
            same_row_right = cx1 >= lx1 and abs(ccy - lcy) <= max(1.5 * lh, cy2 - cy1)
            same_column_below = (
                cy1 >= ly1
                and max(lx1, cx1) <= min(lx2, cx2) + lh
                and cy1 - ly2 <= 4 * lh
            )
            if not (same_row_right or same_column_below):
                continue
            if same_row_right:
                score = max(0.0, cx1 - lx2) / lh + abs(ccy - lcy) / lh
            else:
                score = 2.0 + max(0.0, cy1 - ly2) / lh + abs(cx1 - lx1) / lh
            candidates.append((score, candidate, value))
        if candidates:
            _score, candidate, value = min(candidates, key=lambda item: item[0])
            add(field_info[0], field_info[1], value, field_info[2], [label_record["id"], candidate["id"]])
    return list(extracted.values())


def compact_image_for_ollama(image_bytes: bytes, max_side: int = 1024) -> bytes:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=78, optimize=True)
    return output.getvalue()


@st.cache_data(ttl=5, max_entries=1, show_spinner=False)
def installed_ollama_models() -> list[str]:
    """Return locally installed Ollama model tags for model selectors."""
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/tags", method="GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            body = json.loads(response.read().decode("utf-8"))
        names = sorted(
            {
                str(item.get("name", "")).strip()
                for item in body.get("models", [])
                if str(item.get("name", "")).strip()
            }
        )
    except (OSError, ValueError, urllib.error.URLError):
        names = []
    return names or ["qwen3-vl:4b"]


def ollama_model_selector(label: str, key: str) -> str:
    models = installed_ollama_models()
    current = st.session_state.get(key)
    if current not in models:
        preferred = "qwen3-vl:4b" if "qwen3-vl:4b" in models else models[0]
        st.session_state[key] = preferred
    return st.selectbox(label, options=models, key=key)


def parse_ollama_json(content: object) -> dict:
    """Parse JSON even when a model wraps it in prose, fences, or think tags."""
    if isinstance(content, dict):
        return content
    text = str(content or "").strip()
    if not text:
        raise ValueError("응답 내용이 비어 있습니다.")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    candidates = [text]
    candidates.extend(
        match.strip()
        for match in re.findall(
            r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
        )
    )
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        for match in re.finditer(r"\{", candidate):
            try:
                parsed, _end = decoder.raw_decode(candidate[match.start() :])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    preview = re.sub(r"\s+", " ", text)[:160]
    raise ValueError(f"JSON 객체를 찾을 수 없습니다. 응답 시작: {preview}")


def parse_ollama_message_json(body: dict) -> dict:
    """Read normal Ollama output and Qwen3-VL's JSON-in-thinking output."""
    message = body.get("message", {})
    parse_errors = []
    for field in ("content", "thinking"):
        value = message.get(field)
        if not value:
            continue
        try:
            return parse_ollama_json(value)
        except ValueError as exc:
            parse_errors.append(f"{field}: {exc}")
    if parse_errors:
        raise ValueError(" / ".join(parse_errors))
    done_reason = body.get("done_reason", "unknown")
    raise ValueError(f"content와 thinking이 모두 비어 있습니다. 종료 사유: {done_reason}")


TITLE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "fields": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "label": {"type": "string"},
                    "value": {"type": "string"},
                    "category": {"type": "string"},
                    "source_text_ids": {"type": "array", "items": {"type": "string"}},
                    "confirmed": {"type": "boolean"},
                },
                "required": ["field", "label", "value", "category", "source_text_ids", "confirmed"],
            },
        }
    },
    "required": ["fields"],
}


RELATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "layout_id": {"type": "string"},
                    "text_id": {"type": "string"},
                    "dimension_text": {"type": "string"},
                    "geometry_type": {"type": "string"},
                    "geometry_description": {"type": "string"},
                    "relation_type": {"type": "string"},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["layout_id", "text_id", "dimension_text", "geometry_type", "geometry_description", "relation_type", "confidence", "reason"],
            },
        },
        "unresolved": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "layout_id": {"type": "string"},
                    "text_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["layout_id", "text_id", "reason"],
            },
        },
    },
    "required": ["relations", "unresolved"],
}

GEOMETRY_REGION_SCHEMA = {
    "type": "object",
    "properties": {
        "regions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "layout_id": {"type": "string"},
                    "bbox_normalized": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["layout_id", "bbox_normalized", "confidence"],
            },
        }
    },
    "required": ["regions"],
}


def call_ollama_title_metadata(
    result: dict, model: str, include_image: bool = False
) -> list[dict]:
    records = [
        {"id": item["id"], "text": item["text"], "bbox": record_box(item)}
        for item in result.get("records", [])
    ]
    rule_fields = result.get("title_metadata", [])
    prompt = (
        "Extract structured metadata from this mechanical drawing title block. Ignore dimension callouts "
        "that leaked from views outside the title grid. Return JSON only: {fields:[{field,label,value," 
        "category,source_text_ids,confirmed}]}. Categories: cad_setting,general_tolerance,identity," 
        "manufacturing,administrative. Important fields include unit,scale,material,quantity,part_name," 
        "part_number,drawing_number,surface_treatment,weight,date,designer,checker,approver and general "
        "tolerances. You must check every OCR token and return every supported value that is visibly "
        "present, not only date and scale. Explicitly look for units, scale, material (such as S45C), "
        "quantity, finish/surface treatment, drawing number, X./.X/.XX/.XXX linear tolerances, angular "
        "tolerances, unspecified chamfer C0.5, unspecified fillet R0.5, and GB/T 1184-H. Never invent "
        "missing values. Preserve original values; labels may be Chinese. OCR data: "
        + json.dumps({"ocr": records, "rule_fields": rule_fields}, ensure_ascii=False)
    )
    message = {"role": "user", "content": prompt}
    if include_image:
        optimized_image = compact_image_for_ollama(result["preview_png"])
        message["images"] = [base64.b64encode(optimized_image).decode("ascii")]
    request_body = {
        "model": model,
        "stream": False,
        "format": TITLE_JSON_SCHEMA,
        "think": False,
        "messages": [message],
        "options": {"temperature": 0, "num_predict": 1400, "num_ctx": 6144},
        "keep_alive": "10m",
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (TimeoutError, socket.timeout) as exc:
        raise RuntimeError(
            "Ollama가 15분 안에 응답하지 못했습니다. 이미지 분석을 끄거나 더 작은 모델을 사용하세요."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("Ollama에 연결할 수 없습니다. Ollama가 실행 중인지 확인하세요.") from exc
    try:
        parsed = parse_ollama_message_json(body)
    except ValueError as exc:
        raise RuntimeError(f"Ollama 표제란 JSON 해석 실패: {exc}") from exc
    return parsed.get("fields", [])


def _polygon_to_base_orientation(
    polygon: list, rotation: int, base_width: int, base_height: int
) -> list[list[float]]:
    points = []
    for point in polygon:
        rotated_x, rotated_y = map(float, point[:2])
        if rotation == 90:
            x, y = base_width - rotated_y, rotated_x
        elif rotation == 270:
            x, y = rotated_y, base_height - rotated_x
        else:
            x, y = rotated_x, rotated_y
        points.append(
            [
                min(max(x, 0.0), float(base_width)),
                min(max(y, 0.0), float(base_height)),
            ]
        )
    return points


def _merge_multidirection_records(records: list[dict]) -> list[dict]:
    kept: list[dict] = []
    ordered = sorted(
        records,
        key=lambda item: float(item.get("confidence") or 0.0),
        reverse=True,
    )
    for record in ordered:
        box = record_box(record)
        if box is None:
            continue
        duplicate = False
        for existing in kept:
            existing_box = record_box(existing)
            if existing_box is None:
                continue
            same_text = str(record.get("text", "")).replace(" ", "") == str(
                existing.get("text", "")
            ).replace(" ", "")
            if bbox_iou(list(box), list(existing_box)) >= (0.18 if same_text else 0.45):
                duplicate = True
                break
        if not duplicate:
            kept.append(record)
    kept.sort(key=lambda item: (record_box(item) or (0, 0, 0, 0))[1::-1])
    for index, record in enumerate(kept, start=1):
        record["id"] = f"text_{index:03d}"
    return kept


def run_layout_ocr(image_bytes: bytes, bbox: list[int], scale: float, rotation: int) -> dict:
    source = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    x1, y1, x2, y2 = bbox
    crop = source.crop((x1, y1, x2, y2))
    if scale != 1.0:
        crop = crop.resize(
            (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
            Image.Resampling.BICUBIC,
        )
    base_crop = crop
    records = []
    rotations = [0, 90, 270] if rotation == -1 else [rotation]
    for pass_rotation in rotations:
        working_crop = (
            base_crop.rotate(pass_rotation, expand=True, fillcolor="white")
            if pass_rotation
            else base_crop
        )
        predictions = get_ocr_engine().predict(np.asarray(working_crop))
        pass_records = []
        for prediction in predictions:
            pass_records.extend(normalize_ocr_prediction(prediction))
        for record in pass_records:
            record["polygon"] = _polygon_to_base_orientation(
                record.get("polygon") or [],
                pass_rotation,
                base_crop.width,
                base_crop.height,
            )
            record["detected_rotation"] = pass_rotation
        records.extend(pass_records)
    records = _merge_multidirection_records(records)
    records, rejected_records = filter_ocr_false_positives(records)
    preview = io.BytesIO()
    base_crop.save(preview, format="PNG")
    return {
        "bbox": bbox,
        "scale": scale,
        "rotation": 0,
        "ocr_rotations": rotations,
        "preview_png": preview.getvalue(),
        "records": records,
        "rejected_records": rejected_records,
        "tolerance_groups": propose_tolerance_groups(records),
    }


def draw_ocr_overlay(result: dict) -> Image.Image:
    image = Image.open(io.BytesIO(result["preview_png"])).convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(image.size) / 250))
    for record in result["records"]:
        polygon = record.get("polygon") or []
        if len(polygon) < 2:
            continue
        points = [(round(float(point[0])), round(float(point[1]))) for point in polygon]
        color = "#DC2626" if record.get("is_dimension_candidate") else "#16A34A"
        draw.line(points + [points[0]], fill=color, width=line_width)
        label_x, label_y = points[0]
        label = str(record.get("id", "text"))
        label_box = draw.textbbox((label_x, max(0, label_y - 15)), label)
        draw.rectangle(label_box, fill="white")
        draw.text((label_x, max(0, label_y - 15)), label, fill=color)
    return image


def _mask_ocr_text(crop: np.ndarray, result: dict | None) -> np.ndarray:
    cleaned = crop.copy()
    if not result or int(result.get("rotation", 0)) != 0:
        return cleaned
    scale = float(result.get("scale", 1.0)) or 1.0
    for record in result.get("records", []):
        polygon = record.get("polygon") or []
        if not polygon:
            continue
        points = np.asarray(
            [[float(point[0]) / scale, float(point[1]) / scale] for point in polygon],
            dtype=np.int32,
        )
        x, y, width, height = cv2.boundingRect(points)
        padding = max(2, round(min(width, height) * 0.15))
        cv2.rectangle(
            cleaned,
            (max(0, x - padding), max(0, y - padding)),
            (min(cleaned.shape[1] - 1, x + width + padding), min(cleaned.shape[0] - 1, y + height + padding)),
            (255, 255, 255),
            thickness=-1,
        )
    return cleaned


def _view_vectors(crop: np.ndarray, result: dict | None) -> tuple[list, list]:
    cleaned = _mask_ocr_text(crop, result)
    gray = cv2.cvtColor(cleaned, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    min_length = max(12, round(min(gray.shape) * 0.035))
    raw_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(18, min_length),
        minLineLength=min_length,
        maxLineGap=max(3, round(min_length * 0.18)),
    )
    lines = []
    seen = set()
    for raw in [] if raw_lines is None else raw_lines[:, 0]:
        x1, y1, x2, y2 = map(int, raw)
        key = tuple(round(value / 3) for value in (x1, y1, x2, y2))
        reverse = (key[2], key[3], key[0], key[1])
        if key in seen or reverse in seen:
            continue
        seen.add(key)
        lines.append((x1, y1, x2, y2))

    blurred = cv2.medianBlur(gray, 5)
    min_radius = max(3, round(min(gray.shape) * 0.012))
    raw_circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(12, min_radius * 2),
        param1=120,
        param2=24,
        minRadius=min_radius,
        maxRadius=max(min_radius + 1, round(min(gray.shape) * 0.30)),
    )
    circle_candidates = [] if raw_circles is None else [tuple(map(int, circle)) for circle in np.round(raw_circles[0])]
    supported = []
    for cx, cy, radius in circle_candidates:
        samples = 96
        hits = 0
        for angle in np.linspace(0, 2 * np.pi, samples, endpoint=False):
            found = False
            for delta in (-2, -1, 0, 1, 2):
                px = round(cx + (radius + delta) * np.cos(angle))
                py = round(cy + (radius + delta) * np.sin(angle))
                if 0 <= px < edges.shape[1] and 0 <= py < edges.shape[0] and edges[py, px]:
                    found = True
                    break
            hits += int(found)
        if hits / samples >= 0.48:
            supported.append((cx, cy, radius))
    circles = []
    for candidate in sorted(supported, key=lambda item: item[2], reverse=True):
        cx, cy, radius = candidate
        duplicate = next(
            (
                existing
                for existing in circles
                if np.hypot(cx - existing[0], cy - existing[1]) <= max(5, radius * 0.12)
                and abs(radius - existing[2]) <= max(4, radius * 0.18)
            ),
            None,
        )
        if duplicate is None:
            circles.append(candidate)
    return lines, circles


def generate_dxf_from_project(
    image_bytes: bytes,
    layouts: list[dict],
    ocr_results: dict,
    relation_result: dict,
    pixels_per_mm: float,
    geometry_regions: dict[str, list[int]] | None = None,
) -> tuple[bytes, bytes, dict]:
    source = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    preview = source.copy()
    doc = ezdxf.new("R2018", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1
    doc.layers.add("GEOMETRY", color=7, lineweight=25)
    doc.layers.add("CIRCLES", color=1, lineweight=25)
    doc.layers.add("DIMENSION_TEXT", color=2)
    doc.layers.add("RELATION_NOTES", color=3)
    msp = doc.modelspace()
    offset_x = 0.0
    line_count = circle_count = text_count = 0
    included_layouts = []
    relations_by_layout: dict[str, list[dict]] = {}
    for relation in relation_result.get("relations", []):
        relations_by_layout.setdefault(str(relation.get("layout_id", "")), []).append(relation)

    for layout in layouts:
        if layout.get("type") in OCR_EXCLUDED_LAYOUT_TYPES | {"표제란", "기술 요구사항", "일반 주석", "치수/주석 영역"}:
            continue
        layout_x1, layout_y1, _layout_x2, _layout_y2 = map(int, layout["bbox"])
        x1, y1, x2, y2 = map(
            int, (geometry_regions or {}).get(layout["id"], layout["bbox"])
        )
        crop = source[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        result = ocr_results.get(layout["id"])
        adjusted_result = result
        if result and (x1 != layout_x1 or y1 != layout_y1):
            ocr_scale = float(result.get("scale", 1.0)) or 1.0
            adjusted_result = dict(result)
            adjusted_result["records"] = []
            for record in result.get("records", []):
                shifted = dict(record)
                shifted["polygon"] = [
                    [
                        float(point[0]) - (x1 - layout_x1) * ocr_scale,
                        float(point[1]) - (y1 - layout_y1) * ocr_scale,
                    ]
                    for point in record.get("polygon", [])
                ]
                adjusted_result["records"].append(shifted)
        lines, circles = _view_vectors(crop, adjusted_result)
        view_height_mm = crop.shape[0] / pixels_per_mm
        for lx1, ly1, lx2, ly2 in lines:
            msp.add_line(
                (offset_x + lx1 / pixels_per_mm, view_height_mm - ly1 / pixels_per_mm),
                (offset_x + lx2 / pixels_per_mm, view_height_mm - ly2 / pixels_per_mm),
                dxfattribs={"layer": "GEOMETRY"},
            )
            cv2.line(preview, (x1 + lx1, y1 + ly1), (x1 + lx2, y1 + ly2), (220, 38, 38), 1)
            line_count += 1
        for cx, cy, radius in circles:
            msp.add_circle(
                (offset_x + cx / pixels_per_mm, view_height_mm - cy / pixels_per_mm),
                radius / pixels_per_mm,
                dxfattribs={"layer": "CIRCLES"},
            )
            cv2.circle(preview, (x1 + cx, y1 + cy), radius, (22, 163, 74), 2)
            circle_count += 1
        result = ocr_results.get(layout["id"], {})
        ocr_scale = float(result.get("scale", 1.0)) or 1.0
        for record in result.get("records", []):
            if not record.get("is_dimension_candidate"):
                continue
            box = record_box(record)
            if box is None:
                continue
            tx = offset_x + box[0] / ocr_scale / pixels_per_mm
            ty = view_height_mm - box[1] / ocr_scale / pixels_per_mm
            msp.add_text(
                str(record.get("text", "")),
                height=2.5,
                dxfattribs={"layer": "DIMENSION_TEXT", "insert": (tx, ty)},
            )
            text_count += 1
        relation_lines = [
            f"{item.get('dimension_text', '')}: {item.get('geometry_description', '')}"
            for item in relations_by_layout.get(layout["id"], [])
        ]
        if relation_lines:
            msp.add_mtext(
                "\\P".join(relation_lines),
                dxfattribs={
                    "layer": "RELATION_NOTES",
                    "insert": (offset_x, -5.0),
                    "char_height": 2.0,
                },
            )
        included_layouts.append(layout["id"])
        cv2.rectangle(preview, (x1, y1), (x2, y2), (37, 99, 235), 2)
        offset_x += crop.shape[1] / pixels_per_mm + 20.0

    stream = io.StringIO()
    doc.write(stream)
    preview_image = Image.fromarray(preview)
    preview_buffer = io.BytesIO()
    preview_image.save(preview_buffer, format="PNG")
    stats = {
        "layouts": included_layouts,
        "lines": line_count,
        "circles": circle_count,
        "dimension_texts": text_count,
        "pixels_per_mm": pixels_per_mm,
    }
    return stream.getvalue().encode("utf-8"), preview_buffer.getvalue(), stats


def render_pdf_preview(pdf_bytes: bytes, zoom: float = 2.0) -> bytes:
    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pixmap = document[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return pixmap.tobytes("png")


def _confirmed_drawing_scale(ocr_results: dict) -> float:
    for result in ocr_results.values():
        for field in result.get("title_metadata", []):
            if field.get("field") != "scale" or not field.get("confirmed", True):
                continue
            match = re.search(r"(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", str(field.get("value", "")))
            if match and float(match.group(2)):
                return float(match.group(1)) / float(match.group(2))
    return 1.0


def _pdf_line_chains(items: list, tolerance: float = 0.08) -> list[list]:
    chains = []
    current = []
    last = None
    for item in items:
        if item[0] != "l":
            continue
        start, end = item[1], item[2]
        connected = last is not None and math.hypot(start.x - last.x, start.y - last.y) <= tolerance
        if current and not connected:
            chains.append(current)
            current = []
        if not current:
            current.append(start)
        current.append(end)
        last = end
    if current:
        chains.append(current)
    return chains


def _fit_circle(points: list[tuple[float, float]]) -> tuple[float, float, float, float] | None:
    if len(points) < 6:
        return None
    values = np.asarray(points, dtype=float)
    matrix = np.column_stack((2 * values[:, 0], 2 * values[:, 1], np.ones(len(values))))
    target = values[:, 0] ** 2 + values[:, 1] ** 2
    try:
        cx, cy, constant = np.linalg.lstsq(matrix, target, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    radius_squared = constant + cx * cx + cy * cy
    if radius_squared <= 0:
        return None
    radius = math.sqrt(radius_squared)
    distances = np.hypot(values[:, 0] - cx, values[:, 1] - cy)
    relative_error = float(np.sqrt(np.mean((distances - radius) ** 2)) / radius)
    return float(cx), float(cy), radius, relative_error


def _nominal_number(text: str) -> float | None:
    cleaned = re.sub(r"^[^0-9+\-.]*", "", str(text).strip())
    match = re.search(r"(?<![+\-])\d+(?:\.\d+)?", cleaned)
    return float(match.group()) if match else None


def _relation_constraints(relation_result: dict) -> list[dict]:
    constraints = []
    width_values_by_layout: dict[str, list[float]] = {}
    for relation in relation_result.get("relations", []):
        if str(relation.get("geometry_type", "")).strip().lower() != "width":
            continue
        value = _nominal_number(str(relation.get("dimension_text", "")))
        if value is not None:
            width_values_by_layout.setdefault(str(relation.get("layout_id", "")), []).append(value)
    for index, relation in enumerate(relation_result.get("relations", []), start=1):
        text = str(relation.get("dimension_text", "")).strip()
        nominal = _nominal_number(text)
        if nominal is None:
            continue
        geometry_type = str(relation.get("geometry_type", "")).strip().lower()
        relation_type = str(relation.get("relation_type", "")).strip().lower()
        description = str(relation.get("geometry_description", "")).strip().lower()
        is_center_location = any(
            word in description
            for word in ("center", "centre", "centerline", "중심", "중심선")
        ) and any(
            word in description
            for word in ("distance", "location", "offset", "거리", "위치")
        )
        layout_widths = width_values_by_layout.get(str(relation.get("layout_id", "")), [])
        is_half_extent = geometry_type == "width" and any(
            other > nominal and math.isclose(other, nominal * 2, rel_tol=0.002, abs_tol=0.01)
            for other in layout_widths
        )

        # The structured geometry type is authoritative. Words such as "hole" in a
        # description identify the target feature, not necessarily a diameter.
        if re.search(r"(?:^|\s)m\d", text.lower()) or geometry_type == "thread":
            kind = "thread"
        elif geometry_type == "width":
            kind = (
                "horizontal_location"
                if is_center_location or is_half_extent or "location" in relation_type
                else "width"
            )
        elif geometry_type == "height":
            kind = "vertical_location" if is_center_location or "location" in relation_type else "height"
        elif geometry_type == "diameter":
            kind = "diameter"
        elif geometry_type == "radius":
            kind = "radius"
        elif geometry_type == "angle":
            kind = "angle"
        elif "⌀" in text or "ø" in text.lower():
            kind = "diameter"
        elif re.search(r"(?:^|\s)r\s*\d", text, re.IGNORECASE):
            kind = "radius"
        elif any(word in description for word in ("height", "vertical", "높이", "세로")):
            kind = "height"
        elif any(word in description for word in ("width", "horizontal", "폭", "가로")):
            kind = "width"
        else:
            kind = "linear"
        tolerance_values = re.findall(r"[+\-]\d+(?:\.\d+)?", text[text.find(str(int(nominal)) if nominal.is_integer() else str(nominal)) + 1 :])
        constraints.append(
            {
                "id": f"constraint_{index:03d}",
                "layout_id": str(relation.get("layout_id", "")),
                "text_id": str(relation.get("text_id", "")),
                "text": text,
                "kind": kind,
                "nominal": nominal,
                "upper_tolerance": float(tolerance_values[0]) if tolerance_values else None,
                "lower_tolerance": float(tolerance_values[1]) if len(tolerance_values) > 1 else None,
                "confidence": float(relation.get("confidence", 0) or 0),
                "status": "pending",
                "entity": None,
                "measured": None,
                "error": None,
            }
        )
    return constraints


def _layout_for_pdf_view(view_rect, layouts: list[dict], page_rect, image_size) -> str | None:
    image_width, image_height = image_size
    pdf_box = [
        float(view_rect.x0) / float(page_rect.width) * image_width,
        float(view_rect.y0) / float(page_rect.height) * image_height,
        float(view_rect.x1) / float(page_rect.width) * image_width,
        float(view_rect.y1) / float(page_rect.height) * image_height,
    ]
    eligible = [
        layout
        for layout in layouts
        if layout.get("type") not in OCR_EXCLUDED_LAYOUT_TYPES
        | {"표제란", "기술 요구사항", "일반 주석", "치수/주석 영역"}
    ]
    best = max(eligible, key=lambda layout: bbox_iou(pdf_box, layout["bbox"]), default=None)
    return best["id"] if best and bbox_iou(pdf_box, best["bbox"]) >= 0.1 else None


def generate_vector_pdf_dxf(
    pdf_bytes: bytes,
    ocr_results: dict,
    relation_result: dict,
    layouts: list[dict],
    image_size: tuple[int, int],
) -> tuple[bytes, bytes, dict]:
    """Extract only mechanical-view geometry from a vector PDF at real scale."""
    source_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page = source_doc[0]
    factor = 25.4 / 72.0
    drawing_scale = _confirmed_drawing_scale(ocr_results)
    constraints = _relation_constraints(relation_result)
    drawings = page.get_drawings()
    page_area = float(page.rect.width * page.rect.height)
    view_drawings = [
        drawing
        for drawing in drawings
        if float(drawing.get("width") or 0) >= 0.75
        and len(drawing.get("items", [])) >= 20
        and float(drawing["rect"].width * drawing["rect"].height) < page_area * 0.35
        and drawing["rect"].width >= 20
        and drawing["rect"].height >= 20
    ]
    if not view_drawings:
        raise RuntimeError("PDF에서 굵은 부품 형상선을 찾지 못했습니다.")
    view_drawings.sort(key=lambda drawing: (drawing["rect"].y0, drawing["rect"].x0))

    doc = ezdxf.new("R2018", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1
    doc.header["$LTSCALE"] = 0.35
    if "DRAWING2CAD" not in doc.appids:
        doc.appids.add("DRAWING2CAD")
    doc.layers.add("VISIBLE", color=7, lineweight=25)
    doc.layers.add("HIDDEN", color=3, linetype="DASHED")
    doc.layers.add("CENTER", color=4, linetype="CENTER")
    msp = doc.modelspace()
    line_count = dashed_count = circle_count = arc_count = polyline_count = 0
    preview_scale = 2.0
    gap = 30.0
    preview_width = sum(float(item["rect"].width) for item in view_drawings) + gap * (len(view_drawings) + 1)
    preview_height = max(float(item["rect"].height) for item in view_drawings) + gap * 2
    preview_image = Image.new(
        "RGB",
        (round(preview_width * preview_scale), round(preview_height * preview_scale)),
        "white",
    )
    preview_draw = ImageDraw.Draw(preview_image)
    pdf_offset = gap
    dxf_offset_mm = 0.0
    for view in view_drawings:
        view_rect = view["rect"]
        layout_id = _layout_for_pdf_view(view_rect, layouts, page.rect, image_size)
        view_constraints = [item for item in constraints if item["layout_id"] == layout_id]
        base_width = float(view_rect.width) * factor / drawing_scale
        base_height = float(view_rect.height) * factor / drawing_scale
        width_values = [item for item in view_constraints if item["kind"] == "width"]
        height_values = [item for item in view_constraints if item["kind"] == "height"]
        width_constraint = max(width_values, key=lambda item: item["nominal"], default=None)
        height_constraint = max(height_values, key=lambda item: item["nominal"], default=None)
        target_width = width_constraint["nominal"] if width_constraint else base_width
        target_height = height_constraint["nominal"] if height_constraint else base_height
        scale_x = target_width / base_width if base_width else 1.0
        scale_y = target_height / base_height if base_height else 1.0
        for item, measured in ((width_constraint, target_width), (height_constraint, target_height)):
            if item:
                item.update(status="applied", entity="VIEW_EXTENT", measured=measured, error=0.0)
        diameter_queue = sorted(
            [item for item in view_constraints if item["kind"] in {"diameter", "thread"}],
            key=lambda item: item["nominal"],
            reverse=True,
        )
        radius_constraints = [item for item in view_constraints if item["kind"] == "radius"]
        associated = [view]
        for drawing in drawings:
            if drawing is view or str(drawing.get("dashes") or "[] 0") == "[] 0":
                continue
            rect = drawing["rect"]
            intersection = rect & view_rect
            center_x = (float(rect.x0) + float(rect.x1)) / 2
            center_y = (float(rect.y0) + float(rect.y1)) / 2
            center_inside = (
                float(view_rect.x0) <= center_x <= float(view_rect.x1)
                and float(view_rect.y0) <= center_y <= float(view_rect.y1)
            )
            rect_area = float(rect.width * rect.height)
            overlap_ratio = (
                float(intersection.width * intersection.height) / rect_area
                if rect_area > 0
                else 0.0
            )
            if center_inside or overlap_ratio >= 0.65:
                associated.append(drawing)

        def base_point(value):
            return (
                (float(value.x) - float(view_rect.x0)) * factor / drawing_scale,
                (float(view_rect.y1) - float(value.y)) * factor / drawing_scale,
            )

        def dxf_point(value):
            x, y = base_point(value)
            return dxf_offset_mm + x * scale_x, y * scale_y

        def preview_point(value):
            return (
                (pdf_offset + float(value.x) - float(view_rect.x0)) * preview_scale,
                (gap + float(value.y) - float(view_rect.y0)) * preview_scale,
            )

        for drawing in associated:
            dashed = drawing is not view
            dash_pattern = str(drawing.get("dashes") or "[] 0")
            layer = "CENTER" if dashed and "86.4" in dash_pattern else ("HIDDEN" if dashed else "VISIBLE")
            for chain in _pdf_line_chains(drawing.get("items", [])):
                base_points = [base_point(point) for point in chain]
                transformed = [(dxf_offset_mm + x * scale_x, y * scale_y) for x, y in base_points]
                fitted = _fit_circle(base_points)
                closed = math.dist(base_points[0], base_points[-1]) <= 0.03
                entity = None
                if fitted and fitted[3] <= 0.0025:
                    base_cx, base_cy, base_radius, _error = fitted
                    cx = dxf_offset_mm + base_cx * scale_x
                    cy = base_cy * scale_y
                    radius = base_radius * (scale_x + scale_y) / 2
                    if closed:
                        constraint = diameter_queue.pop(0) if diameter_queue else None
                        if constraint:
                            radius = constraint["nominal"] / 2
                        entity = msp.add_circle((cx, cy), radius, dxfattribs={"layer": layer})
                        circle_count += 1
                        if constraint:
                            constraint.update(
                                status="applied",
                                entity=f"CIRCLE:{entity.dxf.handle}",
                                measured=radius * 2,
                                error=radius * 2 - constraint["nominal"],
                            )
                            entity.set_xdata("DRAWING2CAD", [(1000, json.dumps(constraint, ensure_ascii=False))])
                    else:
                        constraint = min(
                            radius_constraints,
                            key=lambda item: abs(item["nominal"] - base_radius),
                            default=None,
                        )
                        if constraint and abs(constraint["nominal"] - base_radius) <= max(0.5, base_radius * 0.15):
                            radius = constraint["nominal"]
                        start_angle = math.degrees(math.atan2(transformed[0][1] - cy, transformed[0][0] - cx)) % 360
                        end_angle = math.degrees(math.atan2(transformed[-1][1] - cy, transformed[-1][0] - cx)) % 360
                        middle = transformed[len(transformed) // 2]
                        middle_angle = math.degrees(math.atan2(middle[1] - cy, middle[0] - cx)) % 360
                        if (middle_angle - start_angle) % 360 > (end_angle - start_angle) % 360:
                            start_angle, end_angle = end_angle, start_angle
                        entity = msp.add_arc((cx, cy), radius, start_angle, end_angle, dxfattribs={"layer": layer})
                        arc_count += 1
                        if constraint:
                            constraint.update(
                                status="applied",
                                entity=f"ARC_GROUP:R{radius:g}",
                                measured=radius,
                                error=radius - constraint["nominal"],
                            )
                            entity.set_xdata("DRAWING2CAD", [(1000, json.dumps(constraint, ensure_ascii=False))])
                elif len(transformed) == 2:
                    entity = msp.add_line(transformed[0], transformed[1], dxfattribs={"layer": layer})
                else:
                    entity = msp.add_lwpolyline(transformed[:-1] if closed else transformed, close=closed, dxfattribs={"layer": layer})
                    polyline_count += 1
                for start, end in zip(chain, chain[1:]):
                    preview_draw.line(
                        [preview_point(start), preview_point(end)],
                        fill="#2563EB" if layer == "CENTER" else ("#16A34A" if dashed else "#DC2626"),
                        width=2 if not dashed else 1,
                    )
                    line_count += 1
                    dashed_count += int(dashed)
        pdf_offset += float(view_rect.width) + gap
        dxf_offset_mm += target_width + 10.0

    for constraint in constraints:
        if constraint["status"] == "pending":
            constraint["status"] = "unresolved"
    validation = {
        "applied": sum(item["status"] == "applied" for item in constraints),
        "unresolved": sum(item["status"] == "unresolved" for item in constraints),
        "constraints": constraints,
    }
    stream = io.StringIO()
    doc.write(stream)
    preview_buffer = io.BytesIO()
    preview_image.save(preview_buffer, format="PNG")
    return stream.getvalue().encode("utf-8"), preview_buffer.getvalue(), {
        "mode": "vector_pdf",
        "lines": line_count,
        "dimension_texts": 0,
        "layouts": [f"view_{index:02d}" for index in range(1, len(view_drawings) + 1)],
        "circles": circle_count,
        "arcs": arc_count,
        "polylines": polyline_count,
        "entities": len(msp),
        "dashed_lines": dashed_count,
        "drawing_scale": drawing_scale,
        "validation": validation,
    }


def call_ollama_relations(
    image_bytes: bytes,
    layouts: list[dict],
    ocr_results: dict,
    model: str,
) -> dict:
    compact_layouts = []
    for layout in layouts:
        if (
            layout["id"] not in ocr_results
            or layout["type"] in OCR_EXCLUDED_LAYOUT_TYPES
        ):
            continue
        compact_layouts.append(
            {
                "layout_id": layout["id"],
                "layout_type": layout["type"],
                "analysis_role": (
                    "drawing_metadata" if layout["type"] == "표제란" else "geometry_relation"
                ),
                "bbox": layout["bbox"],
                "ocr_scale": ocr_results[layout["id"]].get("scale", 1.0),
                "ocr_rotation": ocr_results[layout["id"]].get("rotation", 0),
                "ocr": [] if layout["type"] == "표제란" else [
                    {
                        "text_id": record["id"],
                        "text": record["text"],
                        "bbox": record_box(record),
                        "dimension_candidate": record["is_dimension_candidate"],
                    }
                    for record in ocr_results[layout["id"]].get("records", [])
                    if record.get("is_dimension_candidate")
                ],
                "approved_tolerance_groups": [
                    group
                    for group in ocr_results[layout["id"]].get("tolerance_groups", [])
                    if group.get("approved")
                ],
                "title_metadata": (
                    [
                        item
                        for item in ocr_results[layout["id"]].get("title_metadata", [])
                        if item.get("confirmed")
                    ]
                    if layout["type"] == "표제란"
                    else []
                ),
            }
        )
    prompt = (
        "You analyze a mechanical engineering drawing. Connect each confirmed dimension OCR token "
        "to the geometry it controls. Use the full drawing image and the per-layout OCR data below. "
        "Return JSON only with schema: {relations:[{layout_id,text_id,dimension_text,geometry_type," 
        "geometry_description,relation_type,confidence,reason}],unresolved:[{layout_id,text_id,reason}]}. "
        "geometry_type should be one of line,circle,arc,hole,width,height,radius,diameter,angle,other. "
        "Entries with analysis_role=drawing_metadata are global settings and must never be linked "
        "as geometry dimensions. M-thread callouts such as M3 THRU are valid hole specifications. "
        "For a plain linear dimension, inspect the visible dimension line, arrowheads, extension lines, "
        "and their endpoints. Do not infer width versus height from OCR text-box orientation alone. "
        "Use an approved tolerance group's group_id, not one of its component text IDs. "
        "Do not invent a relation when evidence is weak. OCR/layout data: "
        + json.dumps(compact_layouts, ensure_ascii=False)
    )
    request_body = {
        "model": model,
        "stream": False,
        "format": RELATION_JSON_SCHEMA,
        "think": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [
                    base64.b64encode(
                        compact_image_for_ollama(image_bytes, max_side=1600)
                    ).decode("ascii")
                ],
            }
        ],
        "options": {"temperature": 0, "num_predict": 1800, "num_ctx": 8192},
        "keep_alive": "10m",
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (TimeoutError, socket.timeout) as exc:
        raise RuntimeError(
            "Ollama가 15분 안에 관계 분석을 끝내지 못했습니다. 도면을 투상도별로 나누어 분석해야 합니다."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Ollama에 연결할 수 없습니다. Ollama가 실행 중인지 확인하세요."
        ) from exc
    try:
        parsed = parse_ollama_message_json(body)
    except ValueError as exc:
        raise RuntimeError(f"Ollama 관계 JSON 해석 실패: {exc}") from exc
    parsed.setdefault("relations", [])
    parsed.setdefault("unresolved", [])
    return validate_relation_result(parsed, layouts, ocr_results)


def _normalized_dimension_text(value: object) -> str:
    return re.sub(r"\s+", "", str(value or "")).replace("Ø", "⌀").replace("Φ", "⌀")


def _ocr_text_orientation(record: dict) -> str | None:
    box = record_box(record)
    if box is None:
        return None
    width = max(0.0, box[2] - box[0])
    height = max(0.0, box[3] - box[1])
    if width <= 0 or height <= 0:
        return None
    if width >= height * 1.25:
        return "horizontal"
    if height >= width * 1.25:
        return "vertical"
    return None


def validate_relation_result(parsed: dict, layouts: list[dict], ocr_results: dict) -> dict:
    """Normalize VLM suggestions against the confirmed OCR data before CAD uses them."""
    layout_types = {item.get("id"): item.get("type") for item in layouts}
    tokens: dict[str, dict[str, dict]] = {}
    group_aliases: dict[tuple[str, str], tuple[str, str]] = {}
    for layout_id, result in ocr_results.items():
        if layout_types.get(layout_id) in OCR_EXCLUDED_LAYOUT_TYPES | {"표제란"}:
            continue
        layout_tokens = tokens.setdefault(layout_id, {})
        for record in result.get("records", []):
            if record.get("is_dimension_candidate") and record.get("id"):
                layout_tokens[str(record["id"])] = {
                    "text": str(record.get("text", "")),
                    "orientation": _ocr_text_orientation(record),
                }
        for group in result.get("tolerance_groups", []):
            if not group.get("approved") or not group.get("group_id"):
                continue
            group_id = str(group["group_id"])
            merged_text = str(group.get("merged_text", ""))
            orientations = [
                layout_tokens[source_id].get("orientation")
                for source_id in group.get("source_text_ids", [])
                if source_id in layout_tokens and layout_tokens[source_id].get("orientation")
            ]
            layout_tokens[group_id] = {
                "text": merged_text,
                "orientation": orientations[0] if orientations else None,
            }
            for source_id in group.get("source_text_ids", []):
                group_aliases[(layout_id, str(source_id))] = (group_id, merged_text)

    cleaned_relations = []
    seen = set()
    dropped = 0
    corrected = 0
    for raw in parsed.get("relations", []):
        if not isinstance(raw, dict):
            dropped += 1
            continue
        layout_id = str(raw.get("layout_id") or "").strip()
        text_id = str(raw.get("text_id") or "").strip()
        dimension_text = str(raw.get("dimension_text") or "").strip()
        if not layout_id or not text_id or not dimension_text or layout_id not in tokens:
            dropped += 1
            continue

        alias = group_aliases.get((layout_id, text_id))
        if alias and _normalized_dimension_text(alias[1]) == _normalized_dimension_text(dimension_text):
            text_id, dimension_text = alias
            corrected += 1
        token = tokens[layout_id].get(text_id)
        if token is None:
            matched = next(
                (
                    (candidate_id, candidate)
                    for candidate_id, candidate in tokens[layout_id].items()
                    if _normalized_dimension_text(candidate["text"])
                    == _normalized_dimension_text(dimension_text)
                ),
                None,
            )
            if matched is None:
                dropped += 1
                continue
            text_id, token = matched
            corrected += 1

        relation = dict(raw)
        relation["layout_id"] = layout_id
        relation["text_id"] = text_id
        relation["dimension_text"] = token["text"]
        compact = _normalized_dimension_text(token["text"]).upper()
        if re.match(r"^M\d", compact) and "THRU" in compact:
            if relation.get("geometry_type") != "hole":
                corrected += 1
            relation["geometry_type"] = "hole"
            relation["relation_type"] = "hole_specification"
            relation["geometry_description"] = f"{token['text']} threaded through hole"
        elif compact.startswith("⌀"):
            relation["geometry_type"] = "diameter"
        elif compact.startswith("R"):
            relation["geometry_type"] = "radius"
        key = (layout_id, text_id)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        cleaned_relations.append(relation)

    # Detect ordinate/center locations generically. If a linear value is exactly
    # half of a confirmed overall extent in the same view, it is a center-location
    # constraint rather than another competing view extent.
    by_layout: dict[str, list[dict]] = {}
    for relation in cleaned_relations:
        by_layout.setdefault(relation["layout_id"], []).append(relation)
    for layout_id, layout_relations in by_layout.items():
        typed_values = []
        for relation in layout_relations:
            value = _nominal_number(str(relation.get("dimension_text", "")))
            geometry_type = str(relation.get("geometry_type", "")).lower()
            if value is not None and geometry_type in {"width", "height"}:
                typed_values.append((relation, value, geometry_type))
        for relation in layout_relations:
            value = _nominal_number(str(relation.get("dimension_text", "")))
            token = tokens.get(layout_id, {}).get(str(relation.get("text_id", "")), {})
            orientation = token.get("orientation")
            expected_type = "width" if orientation == "horizontal" else "height" if orientation == "vertical" else None
            if value is None or expected_type is None:
                continue
            is_half_of_extent = any(
                other_type == expected_type
                and other_value > value
                and math.isclose(other_value, value * 2, rel_tol=0.002, abs_tol=0.01)
                for _other, other_value, other_type in typed_values
            )
            if is_half_of_extent:
                relation["geometry_type"] = expected_type
                relation["relation_type"] = (
                    "horizontal_location" if expected_type == "width" else "vertical_location"
                )
                relation["reason"] = str(relation.get("reason", "")) + (
                    " [자동 보정: 문자 방향과 동일 투상도 전체 치수의 1/2 관계가 일치]"
                )
                corrected += 1

    resolved_texts = {
        _normalized_dimension_text(item.get("dimension_text")) for item in cleaned_relations
    }
    cleaned_unresolved = []
    unresolved_seen = set()
    for raw in parsed.get("unresolved", []):
        if not isinstance(raw, dict):
            continue
        layout_id = str(raw.get("layout_id") or "").strip()
        text_id = str(raw.get("text_id") or "").strip()
        token = tokens.get(layout_id, {}).get(text_id)
        if not token or (layout_id, text_id) in seen:
            continue
        if _normalized_dimension_text(token["text"]) in resolved_texts:
            continue
        key = (layout_id, text_id)
        if key in unresolved_seen:
            continue
        unresolved_seen.add(key)
        cleaned_unresolved.append({
            "layout_id": layout_id,
            "text_id": text_id,
            "reason": str(raw.get("reason", "관계를 확정하지 못했습니다.")),
        })

    return {
        "relations": cleaned_relations,
        "unresolved": cleaned_unresolved,
        "validation": {
            "dropped_invalid_or_duplicate": dropped,
            "auto_corrected": corrected,
        },
    }


def call_ollama_geometry_regions(
    image_bytes: bytes, layouts: list[dict], model: str
) -> dict[str, list[int]]:
    image = Image.open(io.BytesIO(image_bytes))
    candidates = [
        {"layout_id": item["id"], "layout_type": item["type"], "bbox_pixels": item["bbox"]}
        for item in layouts
        if item.get("type") not in OCR_EXCLUDED_LAYOUT_TYPES
        | {"표제란", "기술 요구사항", "일반 주석", "치수/주석 영역"}
    ]
    regions = {}
    for layout in candidates:
        lx1, ly1, lx2, ly2 = map(int, layout["bbox_pixels"])
        crop = image.crop((lx1, ly1, lx2, ly2)).convert("RGB")
        crop_buffer = io.BytesIO()
        crop.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        crop.save(crop_buffer, format="JPEG", quality=82)
        prompt = (
            "This image is one cropped orthographic mechanical-drawing view. Locate only the physical "
            "part body, primarily the connected solid object outline and holes. Exclude every thin line "
            "that ends in an arrowhead, reaches a numeric label, or measures width/height; also exclude "
            "leaders, dimension/extension lines, numbers, and whitespace. The tight bbox should normally "
            "not touch the crop edges because dimension graphics surround the central part. Return one "
            "tight bbox around the solid part body. bbox_normalized may use 0..1 coordinates. Layout id: "
            f"{layout['layout_id']}."
        )
        request_body = {
            "model": model,
            "stream": False,
            "format": GEOMETRY_REGION_SCHEMA,
            "think": False,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(crop_buffer.getvalue()).decode("ascii")],
            }],
            "options": {"temperature": 0, "num_predict": 300, "num_ctx": 4096},
            "keep_alive": "10m",
        }
        request = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (TimeoutError, socket.timeout) as exc:
            raise RuntimeError("Ollama 형상 영역 분석이 15분 안에 끝나지 못했습니다.") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError("Ollama에 연결할 수 없습니다.") from exc
        parsed = parse_ollama_message_json(body)
        region_item = next(iter(parsed.get("regions", [])), None)
        values = region_item.get("bbox_normalized", []) if region_item else []
        if len(values) != 4:
            continue
        divisor = 1.0 if max(map(abs, values)) <= 1.5 else 1000.0
        crop_width, crop_height = lx2 - lx1, ly2 - ly1
        x1 = lx1 + round(float(values[0]) / divisor * crop_width)
        y1 = ly1 + round(float(values[1]) / divisor * crop_height)
        x2 = lx1 + round(float(values[2]) / divisor * crop_width)
        y2 = ly1 + round(float(values[3]) / divisor * crop_height)
        x1, y1, x2, y2 = max(lx1, x1), max(ly1, y1), min(lx2, x2), min(ly2, y2)
        if x2 - x1 >= 20 and y2 - y1 >= 20:
            regions[layout["layout_id"]] = [x1, y1, x2, y2]
    return regions


@st.cache_data(max_entries=10, show_spinner=False)
def detect_title_blocks(image: np.ndarray) -> list[list[int]]:
    """Find separate table-like title blocks, preferring the lower drawing area."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(20, width // 80), 1)
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(12, height // 100))
    )
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vertical_kernel)
    grid = cv2.bitwise_or(horizontal, vertical)
    grid = cv2.morphologyEx(
        grid,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(5, width // 300), max(5, height // 300))
        ),
        iterations=2,
    )

    candidates: list[tuple[float, list[int]]] = []
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        area = box_width * box_height
        if (
            box_width < width * 0.12
            or box_height < height * 0.045
            or area < width * height * 0.012
            or y + box_height < height * 0.55
            or box_width / max(box_height, 1) < 1.15
        ):
            continue
        crop = grid[y : y + box_height, x : x + box_width]
        line_density = float(np.count_nonzero(crop)) / max(area, 1)
        if line_density < 0.025:
            continue
        bbox = [x, y, x + box_width, y + box_height]
        candidates.append((line_density * area, bbox))

    selected: list[list[int]] = []
    for _score, bbox in sorted(candidates, key=lambda item: item[0], reverse=True):
        if any(bbox_iou(bbox, existing) > 0.35 for existing in selected):
            continue
        selected.append(bbox)
        if len(selected) == 4:
            break
    return sorted(selected, key=lambda bbox: (bbox[1], bbox[0]))


@st.cache_data(max_entries=10, show_spinner=False)
def detect_layouts(image_bytes: bytes) -> tuple[int, int, list[dict]]:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("이미지를 읽을 수 없습니다.")
    height, width = image.shape[:2]
    detected = DETECT_VIEWS(image)
    layouts = []
    orthographic_number = 0
    for index, item in enumerate(detected, start=1):
        if item["classification"] == "isometric_excluded":
            layout_type = "등각도"
        else:
            orthographic_number += 1
            layout_type = "미분류"
        layouts.append(
            {
                "id": f"layout_{index:02d}",
                "type": layout_type,
                "bbox": item["geometry_bbox"],
                "original_bbox": item["geometry_bbox"],
                "confidence": round(1.0 - min(item["diagonal_line_ratio"], 0.5), 2),
                "source": "auto",
                "confirmed": False,
                "parent_id": None,
            }
        )

    title_boxes = detect_title_blocks(image)
    if not title_boxes:
        title_boxes = [
            [int(width * 0.035), int(height * 0.79), int(width * 0.965), int(height * 0.97)]
        ]
    for title_bbox in title_boxes:
        layouts.append(
            {
                "id": f"layout_{len(layouts) + 1:02d}",
                "type": "표제란",
                "bbox": title_bbox,
                "original_bbox": title_bbox,
                "confidence": 0.82 if len(title_boxes) > 1 else 0.72,
                "source": "auto",
                "confirmed": False,
                "parent_id": None,
            }
        )
    return width, height, layouts


def image_digest(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()[:16]


def initialize_state() -> None:
    st.session_state.setdefault("image_id", None)
    st.session_state.setdefault("image_bytes", None)
    st.session_state.setdefault("source_pdf_bytes", None)
    st.session_state.setdefault("image_name", None)
    st.session_state.setdefault("image_size", None)
    st.session_state.setdefault("layouts", [])
    st.session_state.setdefault("canvas_revision", 0)
    st.session_state.setdefault("pending_canvas_drawing", None)
    st.session_state.setdefault("pending_canvas_signature", None)
    st.session_state.setdefault("table_revision", 0)
    st.session_state.setdefault("upload_revision", 0)
    st.session_state.setdefault("stage", "업로드")
    st.session_state.setdefault("stage_control", "업로드")
    st.session_state.setdefault("navigation_warning", None)
    st.session_state.setdefault("ocr_results", {})
    st.session_state.setdefault("ocr_completed", [])
    st.session_state.setdefault("relation_result", None)
    st.session_state.setdefault("dxf_bytes", None)
    st.session_state.setdefault("dxf_preview", None)
    st.session_state.setdefault("dxf_stats", None)
    st.session_state.setdefault("geometry_regions", {})


def register_image(image_bytes: bytes, image_name: str) -> None:
    digest = image_digest(image_bytes)
    if st.session_state.image_id == digest:
        return
    image = Image.open(io.BytesIO(image_bytes))
    st.session_state.image_id = digest
    st.session_state.image_bytes = image_bytes
    st.session_state.source_pdf_bytes = None
    st.session_state.image_name = image_name
    st.session_state.image_size = image.size
    st.session_state.layouts = []
    st.session_state.ocr_results = {}
    st.session_state.ocr_completed = []
    st.session_state.relation_result = None
    st.session_state.dxf_bytes = None
    st.session_state.dxf_preview = None
    st.session_state.dxf_stats = None
    st.session_state.geometry_regions = {}
    st.session_state.canvas_revision += 1
    st.session_state.pending_canvas_drawing = None
    st.session_state.pending_canvas_signature = None
    st.session_state.table_revision += 1


def run_layout_detection() -> None:
    width, height, layouts = detect_layouts(st.session_state.image_bytes)
    st.session_state.image_size = (width, height)
    st.session_state.layouts = layouts
    st.session_state.canvas_revision += 1
    st.session_state.pending_canvas_drawing = None
    st.session_state.pending_canvas_signature = None
    st.session_state.table_revision += 1


def set_stage(stage: str) -> None:
    # Button callbacks run before the next full script execution, so widget
    # state can be changed safely before stage_control is instantiated again.
    st.session_state.stage_control = stage
    st.session_state.stage = stage


def detect_and_open_layout() -> None:
    run_layout_detection()
    set_stage("레이아웃")


def reset_project() -> None:
    st.session_state.image_id = None
    st.session_state.image_bytes = None
    st.session_state.source_pdf_bytes = None
    st.session_state.image_name = None
    st.session_state.image_size = None
    st.session_state.layouts = []
    st.session_state.pending_canvas_drawing = None
    st.session_state.pending_canvas_signature = None
    st.session_state.ocr_results = {}
    st.session_state.ocr_completed = []
    st.session_state.relation_result = None
    st.session_state.dxf_bytes = None
    st.session_state.dxf_preview = None
    st.session_state.dxf_stats = None
    st.session_state.geometry_regions = {}
    st.session_state.upload_revision += 1
    st.session_state.table_revision += 1
    set_stage("업로드")


def open_ocr_if_confirmed() -> None:
    commit_pending_layout_changes()
    if st.session_state.layouts and all(
        item["confirmed"] for item in st.session_state.layouts
    ):
        st.session_state.navigation_warning = None
        set_stage("OCR")
    else:
        st.session_state.navigation_warning = "아직 확인하지 않은 레이아웃이 있습니다."


def confirm_all_layouts() -> None:
    for item in st.session_state.layouts:
        item["confirmed"] = True
    # Give the editor a new identity so its previous unchecked widget values
    # cannot overwrite the callback result on the following rerun.
    st.session_state.table_revision += 1


def scaled_background(image_bytes: bytes, max_width: int = 1120):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    scale = min(1.0, max_width / image.width)
    canvas_width = max(1, int(round(image.width * scale)))
    canvas_height = max(1, int(round(image.height * scale)))
    return image.resize((canvas_width, canvas_height)), scale, canvas_width, canvas_height


def initial_drawing(layouts: list[dict], scale: float) -> dict:
    objects = []
    for layout in layouts:
        x1, y1, x2, y2 = layout["bbox"]
        color = CLASS_COLORS.get(layout["type"], CLASS_COLORS["미분류"])
        objects.append(
            {
                "type": "rect",
                "name": layout["id"],
                "layoutId": layout["id"],
                "data": {"layout_id": layout["id"]},
                "left": x1 * scale,
                "top": y1 * scale,
                "width": (x2 - x1) * scale,
                "height": (y2 - y1) * scale,
                "fill": color + "18",
                "stroke": color,
                "strokeWidth": 3,
                "selectable": True,
            }
        )
    return {"version": "4.4.0", "objects": objects}


def bbox_iou(first: list[int], second: list[int]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    if intersection == 0:
        return 0.0
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def update_layouts_from_canvas(
    objects: list[dict], scale: float, new_layout_type: str = "미분류"
) -> None:
    old_by_id = {item["id"]: item for item in st.session_state.layouts}
    updated = []
    used_old_ids: set[str] = set()
    new_index = 1
    for obj in objects:
        if obj.get("type") != "rect":
            continue
        left = float(obj.get("left", 0))
        top = float(obj.get("top", 0))
        width = float(obj.get("width", 0)) * float(obj.get("scaleX", 1))
        height = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
        bbox = [
            round(left / scale),
            round(top / scale),
            round((left + width) / scale),
            round((top + height) / scale),
        ]

        # streamlit-drawable-canvas can discard custom Fabric.js properties
        # after a rerun. Read every supported ID location first, then fall back
        # to geometry matching so confirmation/table reruns keep stable IDs.
        object_data = obj.get("data") if isinstance(obj.get("data"), dict) else {}
        layout_id = (
            obj.get("name")
            or obj.get("layoutId")
            or object_data.get("layout_id")
        )
        if layout_id not in old_by_id or layout_id in used_old_ids:
            candidates = [
                item
                for item in st.session_state.layouts
                if item["id"] not in used_old_ids
            ]
            best_match = max(
                candidates,
                key=lambda item: bbox_iou(bbox, item["bbox"]),
                default=None,
            )
            best_iou = bbox_iou(bbox, best_match["bbox"]) if best_match else 0.0
            layout_id = best_match["id"] if best_iou >= 0.20 else None

        if layout_id is None:
            while (
                f"layout_user_{new_index:02d}" in old_by_id
                or f"layout_user_{new_index:02d}" in used_old_ids
            ):
                new_index += 1
            layout_id = f"layout_user_{new_index:02d}"
            new_index += 1

        if layout_id in old_by_id:
            used_old_ids.add(layout_id)
        previous = old_by_id.get(layout_id)
        if previous:
            original = previous["original_bbox"]
            changed = bbox != previous["bbox"]
            source = "edited" if changed or previous["source"] == "edited" else previous["source"]
            layout_type = previous["type"]
            confidence = previous["confidence"]
            confirmed = previous["confirmed"]
            parent_id = previous.get("parent_id")
        else:
            original = bbox
            source = "manual"
            layout_type = new_layout_type
            confidence = None
            confirmed = False
            parent_id = None
        updated.append(
            {
                "id": layout_id,
                "type": layout_type,
                "bbox": bbox,
                "original_bbox": original,
                "confidence": confidence,
                "source": source,
                "confirmed": confirmed,
                "parent_id": parent_id,
            }
        )
    updated_by_id = {item["id"]: item for item in updated}
    changed_or_removed_ids = {
        layout_id
        for layout_id, previous in old_by_id.items()
        if layout_id not in updated_by_id
        or updated_by_id[layout_id]["bbox"] != previous["bbox"]
    }
    if changed_or_removed_ids:
        for layout_id in changed_or_removed_ids:
            st.session_state.ocr_results.pop(layout_id, None)
        st.session_state.ocr_completed = [
            layout_id
            for layout_id in st.session_state.ocr_completed
            if layout_id not in changed_or_removed_ids
        ]
        st.session_state.relation_result = None
        st.session_state.dxf_bytes = None
        st.session_state.dxf_preview = None
        st.session_state.dxf_stats = None
        st.session_state.geometry_regions = {}
    st.session_state.layouts = updated
    st.session_state.table_revision += 1


def commit_pending_layout_changes() -> bool:
    pending = st.session_state.get("pending_canvas_drawing")
    if not pending or not pending.get("objects"):
        return False
    stored_scale = pending.get("scale")
    if stored_scale is None:
        image_width = st.session_state.image_size[0]
        stored_scale = min(1.0, 1120 / image_width)
    scale = float(stored_scale)
    update_layouts_from_canvas(
        pending["objects"], scale, pending.get("new_layout_type", "미분류")
    )
    st.session_state.pending_canvas_drawing = None
    st.session_state.pending_canvas_signature = None
    st.session_state.canvas_revision += 1
    return True


def canvas_objects_have_changes(objects: list[dict], scale: float) -> bool:
    old_by_id = {item["id"]: item for item in st.session_state.layouts}
    if len(objects) != len(old_by_id):
        return True
    used_ids: set[str] = set()
    for obj in objects:
        left = float(obj.get("left", 0))
        top = float(obj.get("top", 0))
        width = float(obj.get("width", 0)) * float(obj.get("scaleX", 1))
        height = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
        bbox = [
            round(left / scale),
            round(top / scale),
            round((left + width) / scale),
            round((top + height) / scale),
        ]
        object_data = obj.get("data") if isinstance(obj.get("data"), dict) else {}
        layout_id = obj.get("name") or obj.get("layoutId") or object_data.get("layout_id")
        if layout_id not in old_by_id or layout_id in used_ids:
            candidates = [item for item in st.session_state.layouts if item["id"] not in used_ids]
            best = max(candidates, key=lambda item: bbox_iou(bbox, item["bbox"]), default=None)
            layout_id = best["id"] if best and bbox_iou(bbox, best["bbox"]) >= 0.20 else None
        if layout_id is None or bbox != old_by_id[layout_id]["bbox"]:
            return True
        used_ids.add(layout_id)
    return False


def canvas_objects_signature(objects: list[dict], scale: float) -> tuple:
    signatures = []
    for index, obj in enumerate(objects):
        left = float(obj.get("left", 0))
        top = float(obj.get("top", 0))
        width = float(obj.get("width", 0)) * float(obj.get("scaleX", 1))
        height = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
        object_data = obj.get("data") if isinstance(obj.get("data"), dict) else {}
        object_id = (
            obj.get("name")
            or obj.get("layoutId")
            or object_data.get("layout_id")
            or f"object_{index}"
        )
        signatures.append(
            (
                str(object_id),
                round(left / scale),
                round(top / scale),
                round((left + width) / scale),
                round((top + height) / scale),
            )
        )
    return tuple(sorted(signatures))


@st.fragment
def render_layout_canvas_editor(
    background: Image.Image,
    scale: float,
    canvas_width: int,
    canvas_height: int,
    canvas_mode: str,
) -> None:
    # Keep this prop stable for the lifetime of the component. Changing
    # initialDrawing after every mouse-up makes the legacy canvas redraw and
    # visibly flash. The live edit remains inside Fabric.js until Save.
    canvas_initial = initial_drawing(st.session_state.layouts, scale)
    new_layout_type = "표제란" if canvas_mode == "표제 박스 추가" else "미분류"
    drawing_color = CLASS_COLORS[new_layout_type]
    canvas_result = st_canvas(
        fill_color=drawing_color + "18",
        stroke_width=3,
        stroke_color=drawing_color,
        background_image=background,
        update_streamlit=True,
        height=canvas_height,
        width=canvas_width,
        drawing_mode="transform" if canvas_mode == "편집" else "rect",
        initial_drawing=canvas_initial,
        display_toolbar=True,
        key=f"layout_canvas_{st.session_state.image_id}_{st.session_state.canvas_revision}",
    )

    if canvas_result.json_data and "objects" in canvas_result.json_data:
        canvas_objects = [
            obj
            for obj in canvas_result.json_data["objects"]
            if obj.get("type") == "rect"
        ]
        # The legacy canvas briefly emits an empty object list while another
        # component triggers a rerun. Never treat that transient state as a
        # request to delete every detected layout; deletion has its own tool.
        if canvas_objects and canvas_objects_have_changes(canvas_objects, scale):
            new_signature = canvas_objects_signature(canvas_objects, scale)
            if new_signature != st.session_state.pending_canvas_signature:
                st.session_state.pending_canvas_drawing = {
                    "version": canvas_result.json_data.get("version", "4.4.0"),
                    "objects": canvas_objects,
                    "scale": scale,
                    "new_layout_type": new_layout_type,
                }
                st.session_state.pending_canvas_signature = new_signature

    with st.container(horizontal=True):
        if st.button(
            "박스 변경 저장",
            type="primary",
            icon=":material/save:",
            disabled=not bool(st.session_state.pending_canvas_drawing),
            key="save_canvas_changes",
        ):
            commit_pending_layout_changes()
            st.rerun(scope="app")
        if st.button(
            "박스 변경 취소",
            icon=":material/undo:",
            disabled=not bool(st.session_state.pending_canvas_drawing),
            key="cancel_canvas_changes",
        ):
            st.session_state.pending_canvas_drawing = None
            st.session_state.pending_canvas_signature = None
            st.session_state.canvas_revision += 1
            st.rerun(scope="app")

    st.caption(
        "박스를 이동하거나 크기를 조절한 뒤 '박스 변경 저장'을 눌러 좌표를 확정하세요. "
        "삭제하려면 박스를 선택한 뒤 캔버스 툴바의 휴지통을 누르세요."
    )


def apply_table_edits(frame: pd.DataFrame) -> None:
    by_id = {item["id"]: item for item in st.session_state.layouts}
    for row in frame.to_dict("records"):
        item = by_id.get(row["id"])
        if not item:
            continue
        if item["type"] != row["type"] or item["confirmed"] != bool(row["confirmed"]):
            item["source"] = "edited" if item["source"] == "auto" else item["source"]
        item["type"] = row["type"]
        item["confirmed"] = bool(row["confirmed"])
        parent_id = row.get("parent_id")
        item["parent_id"] = None if pd.isna(parent_id) or not parent_id else parent_id


def delete_layouts(layout_ids: list[str]) -> None:
    """Delete layouts and clear results that depend on their geometry."""
    deleted = set(layout_ids)
    if not deleted:
        return
    st.session_state.layouts = [
        item for item in st.session_state.layouts if item["id"] not in deleted
    ]
    for layout_id in deleted:
        st.session_state.ocr_results.pop(layout_id, None)
    st.session_state.ocr_completed = [
        layout_id
        for layout_id in st.session_state.ocr_completed
        if layout_id not in deleted
    ]
    st.session_state.relation_result = None
    st.session_state.dxf_bytes = None
    st.session_state.dxf_preview = None
    st.session_state.dxf_stats = None
    st.session_state.geometry_regions = {}
    st.session_state.pending_canvas_drawing = None
    st.session_state.pending_canvas_signature = None
    st.session_state.canvas_revision += 1
    st.session_state.table_revision += 1


def delete_layout_from_component(component_key: str) -> None:
    """Handle a direct-selection delete before the app body reruns."""
    component_state = st.session_state.get(component_key)
    layout_id = getattr(component_state, "deleted_id", None)
    if layout_id and any(
        item["id"] == str(layout_id) for item in st.session_state.layouts
    ):
        delete_layouts([str(layout_id)])


st.set_page_config(
    page_title="Drawing2CAD studio",
    page_icon=":material/architecture:",
    layout="wide",
)
initialize_state()

st.title("Drawing2CAD studio")
st.caption("AI 자동 검출과 사용자 편집을 결합한 기계도면 CAD 변환 작업공간")

st.session_state.stage = st.segmented_control(
    "작업 단계",
    ["업로드", "레이아웃", "OCR", "관계", "DXF"],
    key="stage_control",
    persist_state="session",
)

# The stage control can be clicked directly, bypassing the OCR navigation
# button callback. Persist the last live canvas geometry before any later
# stage reads layout bounding boxes.
if st.session_state.stage != "레이아웃":
    commit_pending_layout_changes()

with st.sidebar:
    st.subheader("프로젝트")
    if st.session_state.image_bytes is None:
        st.caption("아직 업로드한 도면이 없습니다.")
    else:
        width, height = st.session_state.image_size
        st.write(st.session_state.image_name)
        st.caption(f"{width} × {height}px")
        st.button(
            "다른 도면 업로드",
            icon=":material/upload_file:",
            on_click=reset_project,
        )
    st.caption("편집 내용은 현재 브라우저 세션에 유지됩니다.")

if st.session_state.image_bytes is None:
    st.subheader("도면 업로드")
    st.write("기계도면 이미지 한 장을 업로드하면 레이아웃 검토부터 시작합니다.")
    uploaded = st.file_uploader(
        "PDF, PNG, JPG 또는 JPEG 도면",
        type=["pdf", "png", "jpg", "jpeg"],
        key=f"drawing_upload_{st.session_state.upload_revision}",
    )
    if uploaded is not None:
        uploaded_bytes = uploaded.getvalue()
        if uploaded.name.lower().endswith(".pdf"):
            preview_bytes = render_pdf_preview(uploaded_bytes)
            register_image(preview_bytes, uploaded.name)
            st.session_state.source_pdf_bytes = uploaded_bytes
        else:
            register_image(uploaded_bytes, uploaded.name)
        st.success("업로드가 완료됐습니다.", icon=":material/check_circle:")
        with st.container(border=True):
            st.subheader("업로드 미리보기")
            st.image(st.session_state.image_bytes, width="stretch")
            width, height = st.session_state.image_size
            st.caption(f"{st.session_state.image_name} · {width} × {height}px")
        st.button(
            "자동 레이아웃 검출 시작",
            type="primary",
            icon=":material/scan:",
            on_click=detect_and_open_layout,
        )
    st.stop()

if st.session_state.stage == "업로드":
    st.subheader("업로드한 도면")
    st.image(st.session_state.image_bytes, width="stretch")
    width, height = st.session_state.image_size
    st.caption(f"{st.session_state.image_name} · {width} × {height}px")
    if not st.session_state.layouts:
        st.button(
            "자동 레이아웃 검출 시작",
            type="primary",
            icon=":material/scan:",
            on_click=detect_and_open_layout,
        )
    else:
        st.button(
            "레이아웃 검토로 이동",
            type="primary",
            icon=":material/arrow_forward:",
            on_click=set_stage,
            args=("레이아웃",),
        )

elif st.session_state.stage == "레이아웃":
    st.subheader("레이아웃 검토")
    st.caption(
        "도구를 하나 선택해 박스를 수정하세요. 파랑은 투상도, 주황은 등각도, 회색은 표제란입니다."
    )
    background, scale, canvas_width, canvas_height = scaled_background(
        st.session_state.image_bytes
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        canvas_mode = st.segmented_control(
            "캔버스 도구",
            ["편집", "일반 박스 추가", "표제 박스 추가", "박스 삭제"],
            default="편집",
            key="canvas_mode",
        )
        if st.button("자동 검출 다시 실행", icon=":material/refresh:"):
            st.cache_data.clear()
            width, height, layouts = detect_layouts(st.session_state.image_bytes)
            st.session_state.image_size = (width, height)
            st.session_state.layouts = layouts
            st.session_state.canvas_revision += 1
            st.session_state.pending_canvas_drawing = None
            st.session_state.pending_canvas_signature = None
            st.session_state.table_revision += 1
            st.rerun()

    if canvas_mode == "박스 삭제":
        commit_pending_layout_changes()
        st.info(
            "지울 박스를 이미지에서 직접 클릭한 다음 휴지통 버튼을 누르세요.",
            icon=":material/touch_app:",
        )
        image_format = (
            Image.open(io.BytesIO(st.session_state.image_bytes)).format or "PNG"
        ).lower()
        if image_format == "jpg":
            image_format = "jpeg"
        delete_component_key = (
            f"box_delete_{st.session_state.image_id}_{st.session_state.canvas_revision}"
        )
        BOX_DELETE_COMPONENT(
            key=delete_component_key,
            data={
                "image_url": (
                    f"data:image/{image_format};base64,"
                    + base64.b64encode(st.session_state.image_bytes).decode("ascii")
                ),
                "width": st.session_state.image_size[0],
                "height": st.session_state.image_size[1],
                "layouts": [
                    {
                        "id": item["id"],
                        "type": item["type"],
                        "bbox": item["bbox"],
                        "color": CLASS_COLORS.get(
                            item["type"], CLASS_COLORS["미분류"]
                        ),
                    }
                    for item in st.session_state.layouts
                ],
            },
            on_deleted_id_change=lambda: delete_layout_from_component(
                delete_component_key
            ),
        )
    else:
        tool_help = {
            "편집": "박스를 드래그해 이동하거나 모서리를 잡아 크기를 조절하세요.",
            "일반 박스 추가": "누락된 도면 영역을 드래그해 새 박스를 그리세요.",
            "표제 박스 추가": "표제 영역을 드래그하세요. 회색 표제 박스로 추가됩니다.",
        }
        st.info(tool_help[canvas_mode], icon=":material/info:")
        render_layout_canvas_editor(
            background, scale, canvas_width, canvas_height, canvas_mode
        )

    rows = []
    for item in st.session_state.layouts:
        x1, y1, x2, y2 = item["bbox"]
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "confirmed": item["confirmed"],
                "parent_id": item.get("parent_id"),
                "source": item["source"],
                "confidence": item["confidence"],
                "x": x1,
                "y": y1,
                "width": x2 - x1,
                "height": y2 - y1,
            }
        )
    show_layout_details = st.toggle(
        "영역 종류·좌표 상세 설정",
        value=False,
        help="영역 종류, 부모 영역, 좌표를 직접 확인하거나 수정할 때만 여세요.",
    )
    if rows and show_layout_details:
        edited = st.data_editor(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            disabled=["id", "source", "confidence", "x", "y", "width", "height"],
            column_config={
                "id": st.column_config.TextColumn("영역 ID"),
                "type": st.column_config.SelectboxColumn("영역 종류", options=LAYOUT_TYPES, required=True),
                "confirmed": st.column_config.CheckboxColumn("확인 완료"),
                "parent_id": st.column_config.SelectboxColumn(
                    "부모 투상도",
                    options=[item["id"] for item in st.session_state.layouts],
                    help="치수/주석 영역이 어느 투상도에 속하는지 선택합니다.",
                ),
                "source": st.column_config.TextColumn("출처"),
                "confidence": st.column_config.NumberColumn("신뢰도", format="%.2f"),
                "x": st.column_config.NumberColumn("X"),
                "y": st.column_config.NumberColumn("Y"),
                "width": st.column_config.NumberColumn("폭"),
                "height": st.column_config.NumberColumn("높이"),
            },
            key=(
                f"layout_table_{st.session_state.image_id}_"
                f"{st.session_state.table_revision}"
            ),
        )
        apply_table_edits(edited)
    elif not rows:
        st.warning(
            "검출된 영역이 없습니다. 자동 검출을 다시 실행하거나 박스 추가 도구로 영역을 그려주세요.",
            icon=":material/warning:",
        )

    confirmed_count = sum(item["confirmed"] for item in st.session_state.layouts)
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        st.caption(f"총 {len(st.session_state.layouts)}개 · 확인 완료 {confirmed_count}개")
        st.button(
            "모두 확인 완료",
            icon=":material/done_all:",
            on_click=confirm_all_layouts,
        )
        project_payload = {
            "image_name": st.session_state.image_name,
            "image_size": st.session_state.image_size,
            "layouts": st.session_state.layouts,
        }
        st.download_button(
            "레이아웃 JSON 저장",
            json.dumps(project_payload, ensure_ascii=False, indent=2),
            file_name=f"{Path(st.session_state.image_name).stem}_layouts.json",
            mime="application/json",
            icon=":material/download:",
        )

    st.button(
        "OCR 검토로 이동",
        type="primary",
        icon=":material/arrow_forward:",
        on_click=open_ocr_if_confirmed,
    )
    if st.session_state.navigation_warning:
        st.warning(st.session_state.navigation_warning, icon=":material/warning:")

elif st.session_state.stage == "OCR":
    st.subheader("영역별 OCR 검토")
    st.caption(
        "레이아웃에서 확정한 박스 좌표로 원본 도면을 자릅니다. 영역을 선택한 뒤 OCR을 실행하고, "
        "잘못 인식된 문자는 아래 표에서 직접 수정하세요. 등각도는 OCR 대상에서 자동 제외됩니다."
    )

    usable_layouts = [
        item
        for item in st.session_state.layouts
        if item["type"] not in OCR_EXCLUDED_LAYOUT_TYPES
    ]
    if not usable_layouts:
        st.warning("OCR을 실행할 레이아웃이 없습니다.", icon=":material/warning:")
        st.stop()

    layout_by_id = {item["id"]: item for item in usable_layouts}
    st.session_state.ocr_completed = [
        layout_id
        for layout_id in st.session_state.ocr_completed
        if layout_id in layout_by_id
    ]
    completed_ids = set(st.session_state.ocr_completed) & set(layout_by_id)
    st.progress(
        len(completed_ids) / len(usable_layouts),
        text=f"OCR 완료 {len(completed_ids)} / {len(usable_layouts)}개 영역",
    )
    selected_layout_id = st.selectbox(
        "OCR 대상 영역",
        options=list(layout_by_id),
        format_func=lambda layout_id: (
            f"{'✓ ' if layout_id in completed_ids else ''}"
            f"{layout_id} · {layout_by_id[layout_id]['type']}"
        ),
        key="ocr_layout_id",
    )
    selected_layout = layout_by_id[selected_layout_id]
    x1, y1, x2, y2 = selected_layout["bbox"]
    source_image = Image.open(io.BytesIO(st.session_state.image_bytes)).convert("RGB")
    crop_preview = source_image.crop((x1, y1, x2, y2))

    with st.container(border=True):
        st.image(crop_preview, width="stretch")
        st.caption(
            f"{selected_layout_id} · 좌표 ({x1}, {y1})–({x2}, {y2}) · "
            f"{x2 - x1} × {y2 - y1}px"
        )

    with st.container(horizontal=True, vertical_alignment="bottom"):
        ocr_scale = st.selectbox(
            "OCR 확대 배율", [1.0, 1.5, 2.0, 3.0], index=2, key="ocr_scale"
        )
        ocr_rotation = st.selectbox(
            "문자 방향",
            [-1, 0, 90, 270],
            format_func=lambda angle: (
                "자동 · 가로와 세로 모두 인식"
                if angle == -1
                else ("가로만" if angle == 0 else f"{angle}° 방향만")
            ),
            key="ocr_rotation",
        )
        run_ocr_clicked = st.button(
            "선택 영역 OCR 실행",
            type="primary",
            icon=":material/document_scanner:",
        )

    if run_ocr_clicked:
        try:
            with st.spinner("PaddleOCR로 문자를 인식하고 있습니다. 첫 실행은 조금 오래 걸릴 수 있습니다."):
                st.session_state.ocr_results[selected_layout_id] = run_layout_ocr(
                    st.session_state.image_bytes,
                    selected_layout["bbox"],
                    float(ocr_scale),
                    int(ocr_rotation),
                )
                st.session_state.ocr_completed = [
                    layout_id
                    for layout_id in st.session_state.ocr_completed
                    if layout_id != selected_layout_id
                ]
        except Exception as exc:
            st.error(f"OCR 실행 중 오류가 발생했습니다: {exc}")

    result = st.session_state.ocr_results.get(selected_layout_id)
    if result is None:
        st.info("아직 이 영역의 OCR을 실행하지 않았습니다.", icon=":material/info:")
    else:
        records, newly_rejected = filter_ocr_false_positives(result["records"])
        is_title_block = selected_layout["type"] == "표제란"
        if is_title_block:
            for record in records:
                record["is_dimension_candidate"] = False
        if newly_rejected:
            result["records"] = records
            result["rejected_records"] = (
                result.get("rejected_records", []) + newly_rejected
            )
        st.subheader("OCR 박스 확인")
        st.image(draw_ocr_overlay(result), width="stretch")
        st.caption("빨간 박스는 치수 후보, 초록 박스는 일반 문자입니다.")
        rejected_records = result.get("rejected_records", [])
        if rejected_records:
            st.caption(
                f"홀 윤곽으로 판단한 단독 0/O 검출 {len(rejected_records)}개는 자동 제외했습니다."
            )
        st.write(
            f"인식 문자 {len(records)}개 · "
            f"치수 후보 {sum(bool(item['is_dimension_candidate']) for item in records)}개"
        )
        table_rows = [
            {
                "id": item["id"],
                "text": item["text"],
                "confidence": item["confidence"],
                "is_dimension_candidate": item["is_dimension_candidate"],
            }
            for item in records
        ]
        with st.form(f"ocr_form_{selected_layout_id}"):
            edited_ocr = st.data_editor(
                pd.DataFrame(table_rows),
                width="stretch",
                hide_index=True,
                num_rows="dynamic",
                disabled=(
                    ["id", "confidence", "is_dimension_candidate"]
                    if is_title_block
                    else ["id", "confidence"]
                ),
                column_config={
                    "id": st.column_config.TextColumn("문자 ID"),
                    "text": st.column_config.TextColumn("인식 문자", required=True),
                    "confidence": st.column_config.NumberColumn("신뢰도", format="%.3f"),
                    "is_dimension_candidate": st.column_config.CheckboxColumn("치수 후보"),
                },
            )
            save_ocr = st.form_submit_button(
                "OCR 수정 내용 저장", icon=":material/save:"
            )
            if is_title_block:
                complete_ocr = False
            else:
                complete_ocr = st.form_submit_button(
                    "수정 저장 + 이 영역 OCR 완료",
                    type="primary",
                    icon=":material/task_alt:",
                )
        if save_ocr or complete_ocr:
            old_records = {item["id"]: item for item in records}
            saved_records = []
            for index, row in enumerate(edited_ocr.to_dict("records"), start=1):
                record_id = row.get("id")
                if pd.isna(record_id) or not record_id:
                    record_id = f"text_manual_{index:03d}"
                previous = old_records.get(record_id, {})
                saved_records.append(
                    {
                        "id": record_id,
                        "text": str(row.get("text", "")),
                        "confidence": None if pd.isna(row.get("confidence")) else row.get("confidence"),
                        "is_dimension_candidate": bool(row.get("is_dimension_candidate")),
                        "polygon": previous.get("polygon", []),
                    }
                )
            result["records"] = saved_records
            if is_title_block:
                result.pop("title_metadata", None)
            if complete_ocr:
                st.session_state.ocr_completed = sorted(
                    set(st.session_state.ocr_completed) | {selected_layout_id}
                )
                st.success(
                    "OCR 수정 내용을 저장하고 이 영역을 완료 처리했습니다.",
                    icon=":material/check_circle:",
                )
            else:
                st.success("OCR 수정 내용을 저장했습니다.", icon=":material/check_circle:")

        generated_groups = (
            [] if is_title_block else propose_tolerance_groups(result["records"])
        )
        previous_groups = {
            group["group_id"]: group
            for group in result.get("tolerance_groups", [])
        }
        tolerance_groups = []
        for group in generated_groups:
            previous = previous_groups.get(group["group_id"])
            if previous:
                group["approved"] = bool(previous.get("approved", False))
                group["merged_text"] = previous.get("merged_text", group["merged_text"])
            tolerance_groups.append(group)
        result["tolerance_groups"] = tolerance_groups

        if tolerance_groups:
            st.subheader("공차 병합 제안")
            st.caption(
                "문자 박스 거리와 위아래 배치를 이용한 제안입니다. "
                "위 OCR 표를 수정했다면 먼저 ‘OCR 수정 내용 저장’을 누른 뒤, "
                "병합 문구를 확인하고 승인하세요."
            )
            tolerance_rows = [
                {
                    "group_id": group["group_id"],
                    "approved": group["approved"],
                    "merged_text": group["merged_text"],
                    "source_text_ids": ", ".join(group["source_text_ids"]),
                }
                for group in tolerance_groups
            ]
            with st.form(f"tolerance_form_{selected_layout_id}"):
                edited_groups = st.data_editor(
                    pd.DataFrame(tolerance_rows),
                    width="stretch",
                    hide_index=True,
                    disabled=["group_id", "source_text_ids"],
                    column_config={
                        "group_id": st.column_config.TextColumn("병합 ID"),
                        "approved": st.column_config.CheckboxColumn("병합 승인"),
                        "merged_text": st.column_config.TextColumn("병합 결과", required=True),
                        "source_text_ids": st.column_config.TextColumn("원본 문자 ID"),
                    },
                )
                save_groups = st.form_submit_button(
                    "공차 병합 저장", icon=":material/merge_type:"
                )
            if save_groups:
                edited_by_id = {
                    row["group_id"]: row
                    for row in edited_groups.to_dict("records")
                }
                for group in result["tolerance_groups"]:
                    edited_group = edited_by_id.get(group["group_id"])
                    if edited_group:
                        group["approved"] = bool(edited_group["approved"])
                        group["merged_text"] = str(edited_group["merged_text"])
                st.success("공차 병합 결과를 저장했습니다.", icon=":material/check_circle:")

        if is_title_block:
            st.subheader("표제란 자동 구조화")
            st.caption(
                "표제란 OCR을 도면 설정·일반공차·식별정보·제작정보·관리정보로 자동 분류합니다."
            )
            if "title_metadata" not in result:
                result["title_metadata"] = extract_title_metadata_rules(result["records"])

            title_model_key = f"title_model_{selected_layout_id}"
            title_model = ollama_model_selector(
                "표제란 보완 모델",
                title_model_key,
            )
            title_include_image = st.toggle(
                "이미지도 함께 분석",
                value=False,
                help="기본값은 빠른 OCR 텍스트 분석입니다. OCR이 심하게 틀렸을 때만 켜세요.",
                key=f"title_include_image_{selected_layout_id}",
            )
            if st.button(
                "Ollama로 표제란 자동 보완",
                icon=":material/auto_awesome:",
                key=f"title_ollama_{selected_layout_id}",
            ):
                try:
                    fresh_rule_fields = extract_title_metadata_rules(result["records"])
                    existing_fields = {
                        item.get("field"): item
                        for item in result.get("title_metadata", [])
                        if item.get("field")
                    }
                    for item in fresh_rule_fields:
                        existing = existing_fields.get(item["field"])
                        if existing and existing.get("confirmed"):
                            continue
                        existing_fields[item["field"]] = item
                    result["title_metadata"] = list(existing_fields.values())
                    mode_text = "축소 이미지와 OCR" if title_include_image else "OCR 텍스트"
                    with st.spinner(f"Ollama가 {mode_text}로 표제란 항목을 연결하고 있습니다."):
                        ai_fields = call_ollama_title_metadata(
                            result, title_model, title_include_image
                        )
                    merged_fields = {
                        item["field"]: item for item in result["title_metadata"]
                        if item.get("field")
                    }
                    for item in ai_fields:
                        field = str(item.get("field", "")).strip()
                        value = str(item.get("value", "")).strip()
                        if not field or not value:
                            continue
                        if field in merged_fields and str(merged_fields[field].get("value", "")).strip():
                            continue
                        sources = item.get("source_text_ids", "")
                        if isinstance(sources, list):
                            sources = ", ".join(str(source) for source in sources)
                        merged_fields[field] = {
                            "field": field,
                            "label": str(item.get("label", field)),
                            "value": value,
                            "category": str(item.get("category", "identity")),
                            "source_text_ids": str(sources),
                            "confirmed": False,
                        }
                    result["title_metadata"] = list(merged_fields.values())
                    st.success("Ollama 보완 결과를 반영했습니다.", icon=":material/check_circle:")
                except Exception as exc:
                    st.error(f"표제란 자동 보완 중 오류가 발생했습니다: {exc}")

            metadata_columns = [
                "field", "label", "value", "category", "source_text_ids", "confirmed"
            ]
            metadata_frame = pd.DataFrame(result["title_metadata"], columns=metadata_columns)
            with st.form(f"title_metadata_form_{selected_layout_id}"):
                edited_metadata = st.data_editor(
                    metadata_frame,
                    width="stretch",
                    hide_index=True,
                    num_rows="dynamic",
                    disabled=["field", "source_text_ids"],
                    column_config={
                        "field": st.column_config.TextColumn("필드"),
                        "label": st.column_config.TextColumn("항목"),
                        "value": st.column_config.TextColumn("추출값", required=True),
                        "category": st.column_config.SelectboxColumn(
                            "분류",
                            options=[
                                "cad_setting", "general_tolerance", "identity",
                                "manufacturing", "administrative",
                            ],
                            required=True,
                        ),
                        "source_text_ids": st.column_config.TextColumn("근거 문자 ID"),
                        "confirmed": st.column_config.CheckboxColumn("확인"),
                    },
                )
                save_metadata = st.form_submit_button(
                    "표제란 정보 저장", icon=":material/save:"
                )
                complete_metadata = st.form_submit_button(
                    "표제란 정보 확정 + OCR 완료",
                    type="primary",
                    icon=":material/task_alt:",
                )
            if save_metadata or complete_metadata:
                saved_metadata = []
                for row in edited_metadata.to_dict("records"):
                    if pd.isna(row.get("field")) or not row.get("field"):
                        continue
                    saved_metadata.append(
                        {
                            "field": str(row["field"]),
                            "label": str(row.get("label", "")),
                            "value": str(row.get("value", "")),
                            "category": str(row.get("category", "identity")),
                            "source_text_ids": str(row.get("source_text_ids", "")),
                            "confirmed": bool(row.get("confirmed")) or complete_metadata,
                        }
                    )
                result["title_metadata"] = saved_metadata
                if any(item.get("confirmed") for item in saved_metadata):
                    st.session_state.ocr_completed = sorted(
                        set(st.session_state.ocr_completed) | {selected_layout_id}
                    )
                if complete_metadata:
                    st.success("표제란 정보를 확정하고 OCR 완료 처리했습니다.")
                else:
                    st.success(
                        "표제란 정보를 저장했습니다. 확인한 항목은 관계 분석 입력에도 반영됩니다."
                    )

        downloadable = {
            "image_name": st.session_state.image_name,
            "layout_id": selected_layout_id,
            "layout_type": selected_layout["type"],
            "bbox": result["bbox"],
            "scale": result["scale"],
            "rotation": result["rotation"],
            "texts": result["records"],
            "tolerance_groups": result.get("tolerance_groups", []),
            "title_metadata": result.get("title_metadata", []),
        }
        st.download_button(
            "이 영역 OCR JSON 저장",
            json.dumps(downloadable, ensure_ascii=False, indent=2),
            file_name=f"{selected_layout_id}_ocr.json",
            mime="application/json",
            icon=":material/download:",
        )

    completed_ids = set(st.session_state.ocr_completed) & set(layout_by_id)
    remaining_ids = [layout_id for layout_id in layout_by_id if layout_id not in completed_ids]
    if remaining_ids:
        st.info(
            "남은 OCR 대상: " + ", ".join(remaining_ids),
            icon=":material/pending_actions:",
        )
    else:
        st.success(
            "모든 대상 영역의 OCR 검토가 완료됐습니다.",
            icon=":material/check_circle:",
        )
        st.button(
            "관계 분석으로 이동",
            type="primary",
            icon=":material/account_tree:",
            on_click=set_stage,
            args=("관계",),
        )

elif st.session_state.stage == "관계":
    st.subheader("치수–형상 관계 분석")
    st.caption(
        "확정된 영역별 OCR 결과를 모았습니다. 다음 분석에서는 이 문자들을 각 투상도의 선·원·구멍과 연결합니다."
    )
    relation_rows = []
    title_metadata_rows = []
    layout_lookup = {item["id"]: item for item in st.session_state.layouts}
    relationship_layout_ids = set(st.session_state.ocr_completed)
    for layout_id, result in st.session_state.ocr_results.items():
        if (
            layout_lookup.get(layout_id, {}).get("type") == "표제란"
            and any(item.get("confirmed") for item in result.get("title_metadata", []))
        ):
            relationship_layout_ids.add(layout_id)

    for layout_id in sorted(relationship_layout_ids):
        if layout_lookup.get(layout_id, {}).get("type") in OCR_EXCLUDED_LAYOUT_TYPES:
            continue
        result = st.session_state.ocr_results.get(layout_id, {})
        if layout_lookup.get(layout_id, {}).get("type") == "표제란":
            for item in result.get("title_metadata", []):
                if not item.get("confirmed"):
                    continue
                title_metadata_rows.append(
                    {
                        "layout_id": layout_id,
                        "field": item.get("field", ""),
                        "label": item.get("label", ""),
                        "value": item.get("value", ""),
                        "category": item.get("category", ""),
                    }
                )
            continue
        merged_source_ids = {
            source_id
            for group in result.get("tolerance_groups", [])
            if group.get("approved")
            for source_id in group.get("source_text_ids", [])
        }
        for record in result.get("records", []):
            if record["id"] in merged_source_ids:
                continue
            relation_rows.append(
                {
                    "layout_id": layout_id,
                    "layout_type": layout_lookup.get(layout_id, {}).get("type", "미분류"),
                    "text_id": record["id"],
                    "text": record["text"],
                    "dimension_candidate": record["is_dimension_candidate"],
                    "confidence": record["confidence"],
                    "source": "OCR",
                }
            )
        for group in result.get("tolerance_groups", []):
            if not group.get("approved"):
                continue
            relation_rows.append(
                {
                    "layout_id": layout_id,
                    "layout_type": layout_lookup.get(layout_id, {}).get("type", "미분류"),
                    "text_id": group["group_id"],
                    "text": group["merged_text"],
                    "dimension_candidate": True,
                    "confidence": None,
                    "source": "공차 병합",
                }
            )
    if title_metadata_rows:
        st.markdown("#### 적용할 표제란 정보")
        st.dataframe(
            pd.DataFrame(title_metadata_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "layout_id": st.column_config.TextColumn("영역 ID"),
                "field": st.column_config.TextColumn("필드"),
                "label": st.column_config.TextColumn("항목"),
                "value": st.column_config.TextColumn("확정값"),
                "category": st.column_config.TextColumn("분류"),
            },
        )

    if relation_rows:
        st.dataframe(
            pd.DataFrame(relation_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "layout_id": st.column_config.TextColumn("영역 ID"),
                "layout_type": st.column_config.TextColumn("영역 종류"),
                "text_id": st.column_config.TextColumn("문자 ID"),
                "text": st.column_config.TextColumn("확정 문자"),
                "dimension_candidate": st.column_config.CheckboxColumn("치수 후보"),
                "confidence": st.column_config.NumberColumn("OCR 신뢰도", format="%.3f"),
                "source": st.column_config.TextColumn("적용 출처"),
            },
        )
        ollama_model = ollama_model_selector(
            "Ollama 비전 모델", "relation_ollama_model"
        )
        st.caption(
            "관계 분석에는 1600px로 축소한 전체 도면, 치수 후보, 승인된 공차 병합, "
            "구조화된 표제 정보만 전달합니다."
        )
        if st.button(
            "Ollama 관계 분석 실행",
            type="primary",
            icon=":material/hub:",
        ):
            try:
                with st.spinner("Ollama가 치수 문자와 형상의 관계를 분석하고 있습니다."):
                    completed_results = {
                        layout_id: st.session_state.ocr_results[layout_id]
                        for layout_id in relationship_layout_ids
                        if (
                            layout_id in st.session_state.ocr_results
                            and layout_lookup.get(layout_id, {}).get("type")
                            not in OCR_EXCLUDED_LAYOUT_TYPES
                        )
                    }
                    st.session_state.relation_result = call_ollama_relations(
                        st.session_state.image_bytes,
                        st.session_state.layouts,
                        completed_results,
                        ollama_model,
                    )
                    st.session_state.dxf_bytes = None
                    st.session_state.dxf_preview = None
                    st.session_state.dxf_stats = None
                    st.session_state.geometry_regions = {}
            except Exception as exc:
                st.error(f"관계 분석 중 오류가 발생했습니다: {exc}")

        if st.session_state.relation_result:
            relation_result = st.session_state.relation_result
            st.success("관계 분석이 완료됐습니다.", icon=":material/check_circle:")
            validation_summary = relation_result.get("validation", {})
            if validation_summary:
                st.info(
                    "자동 검증 결과: "
                    f"오류·중복 제거 {validation_summary.get('dropped_invalid_or_duplicate', 0)}개, "
                    f"OCR 근거 자동 보정 {validation_summary.get('auto_corrected', 0)}개",
                    icon=":material/fact_check:",
                )
            relations = relation_result.get("relations", [])
            if relations:
                edited_relations = st.data_editor(
                    pd.DataFrame(relations),
                    width="stretch",
                    hide_index=True,
                    num_rows="dynamic",
                    key="relation_editor",
                )
                st.session_state.relation_result["relations"] = edited_relations.to_dict("records")
            unresolved = relation_result.get("unresolved", [])
            if unresolved:
                st.warning(f"연결하지 못한 문자 {len(unresolved)}개가 있습니다.")
                st.dataframe(pd.DataFrame(unresolved), width="stretch", hide_index=True)
            st.download_button(
                "관계 분석 JSON 저장",
                json.dumps(relation_result, ensure_ascii=False, indent=2),
                file_name="drawing_relations.json",
                mime="application/json",
                icon=":material/download:",
            )
            st.button(
                "DXF 생성으로 이동",
                type="primary",
                icon=":material/arrow_forward:",
                on_click=set_stage,
                args=("DXF",),
            )
    else:
        st.warning("확정된 OCR 결과가 없습니다.", icon=":material/warning:")

elif st.session_state.stage == "DXF":
    st.subheader("DXF 생성 및 검토")
    if not st.session_state.relation_result:
        st.warning("먼저 관계 분석을 완료해 주세요.", icon=":material/warning:")
        st.button("관계 분석으로 돌아가기", on_click=set_stage, args=("관계",))
        st.stop()

    st.caption(
        "투상도에서 OCR 문자 영역을 제거한 뒤 선과 원을 벡터화합니다. 관계 분석 결과의 치수 문자는 "
        "DIMENSION_TEXT 레이어, 관계 설명은 RELATION_NOTES 레이어에 저장됩니다."
    )
    if st.session_state.source_pdf_bytes:
        st.success(
            "벡터 PDF가 입력되어 픽셀 재검출 없이 원본 선과 문자를 직접 DXF로 변환합니다.",
            icon=":material/architecture:",
        )
        pixels_per_mm = None
    else:
        pixels_per_mm = st.number_input(
            "축척 보정값 (이미지의 px/mm)",
            min_value=0.1,
            max_value=100.0,
            value=10.0,
            step=0.5,
            help="예: 도면에서 실제 30 mm 길이가 이미지에서 300 px이면 10 px/mm입니다.",
            key="dxf_pixels_per_mm",
        )
        st.info(
            "PNG/JPG에는 실제 길이 정보가 없어 px/mm 보정이 필요합니다. "
            "원본에서 길이를 아는 선의 픽셀 길이 ÷ 표기 치수를 입력하세요.",
            icon=":material/straighten:",
        )
    if st.button(
        "DXF 생성",
        type="primary",
        icon=":material/architecture:",
    ):
        try:
            if st.session_state.source_pdf_bytes:
                with st.spinner("PDF 원본 벡터를 DXF 엔티티로 변환하고 있습니다."):
                    dxf_bytes, preview_bytes, stats = generate_vector_pdf_dxf(
                        st.session_state.source_pdf_bytes,
                        st.session_state.ocr_results,
                        st.session_state.relation_result,
                        st.session_state.layouts,
                        st.session_state.image_size,
                    )
                    st.session_state.geometry_regions = {}
            else:
                with st.spinner("AI가 치수선을 제외한 부품 형상 영역을 찾고 있습니다."):
                    st.session_state.geometry_regions = call_ollama_geometry_regions(
                        st.session_state.image_bytes,
                        st.session_state.layouts,
                        st.session_state.get("relation_ollama_model", "qwen3-vl:4b"),
                    )
                with st.spinner("확정된 형상 영역에서 선과 원을 벡터화하고 있습니다."):
                    dxf_bytes, preview_bytes, stats = generate_dxf_from_project(
                        st.session_state.image_bytes,
                        st.session_state.layouts,
                        st.session_state.ocr_results,
                        st.session_state.relation_result,
                        float(pixels_per_mm),
                        st.session_state.geometry_regions,
                    )
            st.session_state.dxf_bytes = dxf_bytes
            st.session_state.dxf_preview = preview_bytes
            st.session_state.dxf_stats = stats
            st.rerun()
        except Exception as exc:
            st.error(f"DXF 생성 중 오류가 발생했습니다: {exc}")

    if st.session_state.dxf_bytes:
        stats = st.session_state.dxf_stats
        st.success("DXF 생성이 완료됐습니다.", icon=":material/check_circle:")
        if stats.get("mode") == "vector_pdf":
            st.write(
                f"투상도 {len(stats['layouts'])}개 · CAD 엔티티 {stats['entities']}개 · "
                f"원 {stats['circles']}개 · 호 {stats['arcs']}개 · 폴리선 {stats['polylines']}개"
            )
        else:
            st.write(
                f"투상도 {len(stats['layouts'])}개 · 선 {stats['lines']}개 · "
                f"원 {stats['circles']}개 · 치수 문자 {stats['dimension_texts']}개"
            )
        if stats.get("mode") == "vector_pdf":
            st.caption(
                f"변환 방식: 투상도 형상선만 추출 · 적용 축척 {stats['drawing_scale']:g}:1 · "
                f"숨은선/중심선 {stats['dashed_lines']}개"
            )
        else:
            st.caption(f"AI가 자동 확정한 형상 영역: {len(st.session_state.geometry_regions)}개")
        with st.container(border=True):
            st.subheader("벡터 검출 미리보기")
            st.image(st.session_state.dxf_preview, width="stretch")
            if stats.get("mode") == "vector_pdf":
                st.caption(
                    "빨간색은 부품 가시선, 초록색은 숨은선, 파란색은 중심선입니다. "
                    "치수선, 문자, 표제란, 도면 외곽선은 DXF에서 제외했습니다."
                )
            else:
                st.caption("파란 박스는 AI가 찾은 부품 형상 범위, 빨간색은 DXF 선, 초록색은 DXF 원입니다.")
        if stats.get("mode") == "vector_pdf":
            validation = stats.get("validation", {})
            st.subheader("OCR 치수 적용 검증")
            applied = int(validation.get("applied", 0))
            unresolved_count = int(validation.get("unresolved", 0))
            if unresolved_count:
                st.warning(
                    f"OCR 제약 {applied}개 적용 · {unresolved_count}개 미해결",
                    icon=":material/warning:",
                )
            else:
                st.success(
                    f"OCR 제약 {applied}개를 모두 CAD 엔티티에 적용했습니다.",
                    icon=":material/check_circle:",
                )
            constraint_rows = validation.get("constraints", [])
            if constraint_rows:
                st.dataframe(
                    pd.DataFrame(constraint_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "id": st.column_config.TextColumn("제약 ID"),
                        "layout_id": st.column_config.TextColumn("투상도"),
                        "text_id": st.column_config.TextColumn("OCR ID"),
                        "text": st.column_config.TextColumn("도면 치수"),
                        "kind": st.column_config.TextColumn("종류"),
                        "nominal": st.column_config.NumberColumn("목표값", format="%.4f"),
                        "measured": st.column_config.NumberColumn("CAD 측정값", format="%.4f"),
                        "error": st.column_config.NumberColumn("오차", format="%.6f"),
                        "status": st.column_config.TextColumn("상태"),
                        "entity": st.column_config.TextColumn("적용 엔티티"),
                    },
                )
                st.download_button(
                    "제약 검증 JSON 다운로드",
                    json.dumps(validation, ensure_ascii=False, indent=2),
                    file_name=f"{Path(st.session_state.image_name).stem}_constraint_validation.json",
                    mime="application/json",
                    icon=":material/download:",
                )
        st.download_button(
            "DXF 파일 다운로드",
            st.session_state.dxf_bytes,
            file_name=f"{Path(st.session_state.image_name).stem}_reconstructed.dxf",
            mime="application/dxf",
            icon=":material/download:",
            type="primary",
        )
