from __future__ import annotations

import argparse
import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import cv2
from dotenv import load_dotenv


load_dotenv()


VIEW_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "view_type": {
            "type": "string",
            "enum": ["front", "top", "side", "section", "detail", "unknown"],
        },
        "dimensions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "source_group_ids": {"type": "array", "items": {"type": "string"}},
                    "source_token_ids": {"type": "array", "items": {"type": "string"}},
                    "displayed_text": {"type": "string", "maxLength": 100},
                    "kind": {
                        "type": "string",
                        "enum": [
                            "linear",
                            "diameter",
                            "radius",
                            "thread",
                            "depth",
                            "angle",
                            "tolerance_only",
                            "other",
                        ],
                    },
                    "orientation": {
                        "type": "string",
                        "enum": ["horizontal", "vertical", "leader", "unknown"],
                    },
                    "nominal_value": {"type": ["number", "null"]},
                    "upper_tolerance": {"type": ["number", "null"]},
                    "lower_tolerance": {"type": ["number", "null"]},
                    "quantity": {"type": ["integer", "null"]},
                    "thread_spec": {"type": ["string", "null"], "maxLength": 50},
                    "needs_review": {"type": "boolean"},
                    "evidence": {"type": "string", "maxLength": 160},
                },
                "required": [
                    "source_group_ids",
                    "source_token_ids",
                    "displayed_text",
                    "kind",
                    "orientation",
                    "nominal_value",
                    "upper_tolerance",
                    "lower_tolerance",
                    "quantity",
                    "thread_spec",
                    "needs_review",
                    "evidence",
                ],
            },
        },
        "warnings": {
            "type": "array",
            "items": {"type": "string", "maxLength": 160},
        },
    },
    "required": ["view_type", "dimensions", "warnings"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze each split orthographic view with Ollama.")
    parser.add_argument(
        "--views-json", type=Path, default=Path("outputs/split_sample_2/views.json")
    )
    parser.add_argument(
        "--model", default=os.getenv("OLLAMA_VLM_MODEL", "qwen3-vl:4b")
    )
    parser.add_argument(
        "--view",
        action="append",
        help="Analyze only this view id; may be specified more than once.",
    )
    parser.add_argument("--groups-per-call", type=int, default=5)
    return parser.parse_args()


def compact_ocr(payload: dict, groups: list[dict]) -> dict:
    included_ids = {
        token_id for group in groups for token_id in group.get("token_ids", [])
    }
    tokens = []
    for item in payload["tokens"]:
        # Dimension text always carries a digit. Removing notes and title text
        # keeps complex views within the local model's context window.
        if not re.search(r"\d", item["text"]):
            continue
        if item["id"] not in included_ids:
            continue
        tokens.append(
            {
                "id": item["id"],
                "text": item["text"],
                "confidence": item.get("confidence"),
                "polygon": item["polygon"],
                "alternatives": item.get("alternatives", []),
            }
        )
    return {"tokens": tokens, "dimension_groups": groups}


def build_prompt(view_id: str, ocr_payload: dict, groups: list[dict], batch: str) -> str:
    return (
        "Analyze this single cropped orthographic mechanical-drawing view. "
        "Convert only visible engineering dimensions into structured data. "
        "Ignore title-block text, material notes, dates, sheet-zone numbers, view labels, "
        "surface finish and hardness unless they directly form a dimension. OCR was run "
        "both normally and after rotation; alternatives at the same position are competing "
        "readings, not separate dimensions. Merge stacked nominal/upper/lower tolerance "
        "tokens by their visible layout. Preserve diameter, radius, thread, hole quantity, "
        "depth and fit-class meaning. Never infer a value that is not visible. Mark unclear "
        "results needs_review=true. Use one short evidence sentence and do not repeat text. "
        f"View id: {view_id}; batch: {batch}. Units are millimetres. Analyze every supplied "
        "dimension group exactly once.\n\nOCR tokens and proximity groups:\n"
        + json.dumps(compact_ocr(ocr_payload, groups), ensure_ascii=False)
    )


def call_ollama(model: str, prompt: str, image_path: Path, raw_path: Path) -> dict:
    request_payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": VIEW_SCHEMA,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 3000},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(image_path.read_bytes()).decode("ascii")],
            }
        ],
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(request_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=360) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("Cannot connect to Ollama at 127.0.0.1:11434") from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama request timed out") from exc

    raw_path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    message = body.get("message") or {}
    for candidate in (message.get("content"), message.get("thinking")):
        if candidate:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    raise RuntimeError(
        f"No complete JSON (done_reason={body.get('done_reason')}). Raw: {raw_path}"
    )


def crop_for_groups(
    image_path: Path, groups: list[dict], output_path: Path, padding: int = 140
) -> Path:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    x1 = max(0, int(min(group["bbox"][0] for group in groups)) - padding)
    y1 = max(0, int(min(group["bbox"][1] for group in groups)) - padding)
    x2 = min(width, int(max(group["bbox"][2] for group in groups)) + padding)
    y2 = min(height, int(max(group["bbox"][3] for group in groups)) + padding)
    cv2.imwrite(str(output_path), image[y1:y2, x1:x2])
    return output_path


def main() -> int:
    args = parse_args()
    views_path = args.views_json.resolve()
    payload = json.loads(views_path.read_text(encoding="utf-8"))
    root = views_path.parent
    analyzed = 0
    failures = []
    for view in payload["views"]:
        if view["classification"] != "orthographic":
            continue
        if args.view and view["id"] not in args.view:
            continue
        view_dir = root / view["id"]
        fused_path = view_dir / "ocr_fused.json"
        image_path = view_dir / "input.png"
        if not fused_path.exists():
            failures.append({"view_id": view["id"], "error": "ocr_fused.json is missing"})
            continue
        fused = json.loads(fused_path.read_text(encoding="utf-8"))
        groups = fused["dimension_groups"]
        batches = [
            groups[index : index + args.groups_per_call]
            for index in range(0, len(groups), args.groups_per_call)
        ]
        result = {
            "view_type": "unknown",
            "dimensions": [],
            "warnings": [],
        }
        view_failed = False
        for batch_index, batch_groups in enumerate(batches, start=1):
            batch_label = f"{batch_index}/{len(batches)}"
            batch_image = crop_for_groups(
                image_path,
                batch_groups,
                view_dir / f"vlm_batch_{batch_index:02d}.png",
            )
            try:
                batch_result = call_ollama(
                    args.model,
                    build_prompt(view["id"], fused, batch_groups, batch_label),
                    batch_image,
                    view_dir / f"ollama_raw_response_{batch_index:02d}.json",
                )
            except RuntimeError as exc:
                failures.append(
                    {"view_id": view["id"], "batch": batch_label, "error": str(exc)}
                )
                view_failed = True
                break
            if result["view_type"] == "unknown":
                result["view_type"] = batch_result["view_type"]
            result["dimensions"].extend(batch_result["dimensions"])
            result["warnings"].extend(batch_result["warnings"])
            print(f"Analyzed: {view['id']} batch {batch_label}")
        if view_failed:
            continue
        result_path = view_dir / "view_relations.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        view["vlm_analysis"] = str(result_path.resolve())
        analyzed += 1
        print(f"Analyzed: {view['id']}")

    completed_results = []
    for view in payload["views"]:
        if view["classification"] != "orthographic":
            continue
        result_path = root / view["id"] / "view_relations.json"
        if result_path.exists():
            completed_results.append(
                {
                    "view_id": view["id"],
                    "result": json.loads(result_path.read_text(encoding="utf-8")),
                }
            )
    combined_path = root / "all_view_relations.json"
    combined_path.write_text(
        json.dumps({"views": completed_results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload["analysis_summary"] = {
        "model": args.model,
        "analyzed_in_this_run": analyzed,
        "completed_orthographic_views": len(completed_results),
        "combined_result": str(combined_path.resolve()),
        "failures": failures,
    }
    views_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Analyzed this run: {analyzed}; total completed: {len(completed_results)}; "
        f"failures: {len(failures)}"
    )
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
