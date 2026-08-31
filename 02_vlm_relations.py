from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from openai import OpenAI, RateLimitError
from dotenv import load_dotenv


load_dotenv()


DEFAULT_IMAGE = Path("outputs/ocr_sample_1/input_region.png")
DEFAULT_OCR = Path("outputs/ocr_sample_1/ocr_results.json")

RELATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "unit": {"type": "string", "enum": ["mm", "inch", "unknown"]},
        "geometry": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["outer_profile", "circle", "arc", "line", "unknown"],
                    },
                    "description": {"type": "string", "maxLength": 120},
                },
                "required": ["id", "type", "description"],
            },
        },
        "dimensions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "ocr_text": {"type": "string"},
                    "corrected_text": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": [
                            "linear_horizontal",
                            "linear_vertical",
                            "diameter",
                            "radius",
                            "angle",
                            "tolerance_only",
                            "unknown",
                        ],
                    },
                    "nominal_value": {"type": ["number", "null"]},
                    "upper_tolerance": {"type": ["number", "null"]},
                    "lower_tolerance": {"type": ["number", "null"]},
                    "target_geometry_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "evidence": {"type": "string", "maxLength": 180},
                    "needs_review": {"type": "boolean"},
                },
                "required": [
                    "ocr_text",
                    "corrected_text",
                    "type",
                    "nominal_value",
                    "upper_tolerance",
                    "lower_tolerance",
                    "target_geometry_ids",
                    "evidence",
                    "needs_review",
                ],
            },
        },
        "warnings": {
            "type": "array",
            "items": {"type": "string", "maxLength": 180},
        },
    },
    "required": ["unit", "geometry", "dimensions", "warnings"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use a vision-language model to link OCR dimensions to drawing geometry."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--ocr-json", type=Path, default=DEFAULT_OCR)
    parser.add_argument("--output", type=Path, default=Path("outputs/vlm_sample_1/relations.json"))
    parser.add_argument("--model", default=os.getenv("OPENAI_VLM_MODEL", "gpt-5.6-luna"))
    parser.add_argument(
        "--provider",
        choices=["ollama", "openai"],
        default=os.getenv("VLM_PROVIDER", "ollama"),
    )
    parser.add_argument(
        "--ollama-model",
        default=os.getenv("OLLAMA_VLM_MODEL", "qwen3-vl:4b"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Create the request preview without calling the API.",
    )
    return parser.parse_args()


def image_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_prompt(ocr_payload: dict) -> str:
    candidates = [
        {
            "id": item["id"],
            "text": item["text"],
            "confidence": item["confidence"],
            "polygon": item["polygon"],
        }
        for item in ocr_payload.get("dimension_candidates", [])
    ]
    return (
        "Analyze only the cropped primary orthographic view in the attached mechanical "
        "engineering drawing. Identify its visible geometric entities and link every OCR "
        "dimension candidate to the geometry it controls. Correct OCR only when the symbol "
        "or layout is visibly clear in the image. Do not invent hidden or unlabelled values. "
        "A stacked tolerance belongs to the adjacent nominal dimension. A diameter symbol "
        "links to a circle; R links to an arc or rounded outer profile. Mark ambiguous items "
        "with needs_review=true. The source drawing uses millimetres. Keep each description "
        "and evidence field to one short sentence; never repeat a sentence.\n\n"
        "OCR candidates with crop-local pixel polygons:\n"
        + json.dumps(candidates, ensure_ascii=False, indent=2)
    )


def call_ollama(
    model: str, prompt: str, image_path: Path, raw_response_path: Path
) -> dict:
    payload = {
        "model": model,
        "stream": False,
        # Qwen 3 enables thinking by default. For a structured-output request we
        # only need the final JSON in message.content.
        "think": False,
        "format": RELATION_SCHEMA,
        "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 4096},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(image_path.read_bytes()).decode("ascii")],
            }
        ],
    }
    request = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama API returned HTTP {exc.code}: {error_body}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Cannot connect to Ollama at http://localhost:11434. "
            "Install/start Ollama and pull qwen3-vl:4b first."
        ) from exc

    raw_response_path.write_text(
        json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    message = body.get("message") or {}
    content = (message.get("content") or "").strip()
    if not content:
        # Some qwen3-vl Ollama builds place even a think-disabled structured
        # response in message.thinking. Accept it only when it is complete JSON.
        thinking = (message.get("thinking") or "").strip()
        if thinking:
            try:
                return json.loads(thinking)
            except json.JSONDecodeError:
                pass
        done_reason = body.get("done_reason", "unknown")
        raise RuntimeError(
            "Ollama returned no complete JSON in message.content "
            f"(done_reason={done_reason}). Raw response: {raw_response_path}"
        )

    # Be tolerant of models that wrap JSON in a Markdown code fence despite the
    # structured-output request.
    if content.startswith("```"):
        lines = content.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines).strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        content_path = raw_response_path.with_name("ollama_message_content.txt")
        content_path.write_text(content, encoding="utf-8")
        raise RuntimeError(
            "Ollama returned text that is not valid JSON. "
            f"Model content: {content_path}; raw response: {raw_response_path}"
        ) from exc


def main() -> int:
    args = parse_args()
    image_path = args.image.resolve()
    ocr_path = args.ocr_json.resolve()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ocr_payload = json.loads(ocr_path.read_text(encoding="utf-8"))
    prompt = build_prompt(ocr_payload)

    preview = {
        "provider": args.provider,
        "model": args.ollama_model if args.provider == "ollama" else args.model,
        "image": str(image_path),
        "ocr_json": str(ocr_path),
        "prompt": prompt,
        "schema": RELATION_SCHEMA,
    }
    preview_path = output_path.with_name("request_preview.json")
    preview_path.write_text(
        json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.dry_run:
        print(f"Request preview: {preview_path}")
        return 0

    if args.provider == "ollama":
        raw_response_path = output_path.with_name("ollama_raw_response.json")
        try:
            parsed = call_ollama(
                args.ollama_model, prompt, image_path, raw_response_path
            )
        except RuntimeError as exc:
            print(exc)
            return 4
        output_path.write_text(
            json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"VLM relations: {output_path}")
        return 0

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set; only the request preview was created.")
        print(f"Request preview: {preview_path}")
        print("Set the key in the current terminal and run this script again.")
        return 2

    client = OpenAI()
    try:
        response = client.responses.create(
            model=args.model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {
                            "type": "input_image",
                            "image_url": image_data_url(image_path),
                            "detail": "high",
                        },
                    ],
                }
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "engineering_drawing_relations",
                    "strict": True,
                    "schema": RELATION_SCHEMA,
                }
            },
        )
    except RateLimitError as exc:
        message = str(exc)
        if "insufficient_quota" in message:
            print("API quota is unavailable for this API project.")
            print("Add API billing/credits, then run the same command again.")
        else:
            print("The API rate limit was reached. Wait briefly and retry.")
        return 3

    parsed = json.loads(response.output_text)
    output_path.write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"VLM relations: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
