from __future__ import annotations

import argparse
import json
from pathlib import Path

import ezdxf


DEFAULT_RELATIONS = Path("outputs/vlm_sample_3/relations.json")
DEFAULT_OUTPUT = Path("outputs/dxf_sample_3/reconstructed_main_view.dxf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the sample-3 main-view DXF.")
    parser.add_argument("--relations", type=Path, default=DEFAULT_RELATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def has_value(dimensions: list[dict], value: float, kind: str) -> bool:
    return any(
        item.get("type") == kind
        and item.get("nominal_value") is not None
        and abs(float(item["nominal_value"]) - value) < 1e-6
        for item in dimensions
    )


def add_center_mark(msp, center: tuple[float, float], size: float = 3.0) -> None:
    x, y = center
    attrs = {"layer": "CENTER"}
    msp.add_line((x - size, y), (x + size, y), dxfattribs=attrs)
    msp.add_line((x, y - size), (x, y + size), dxfattribs=attrs)


def main() -> int:
    args = parse_args()
    relations = json.loads(args.relations.read_text(encoding="utf-8"))
    dimensions = relations["dimensions"]

    # Dimension values read from the drawing. The topology (a left-open U slot)
    # is inferred from the visible main-view contour.
    required = [
        (38.0, "linear_horizontal"),
        (30.0, "linear_horizontal"),
        (7.5, "linear_horizontal"),
        (15.0, "linear_horizontal"),
        (35.0, "linear_vertical"),
        (27.0, "linear_vertical"),
        (19.0, "linear_vertical"),
    ]
    missing = [f"{value:g} ({kind})" for value, kind in required if not has_value(dimensions, value, kind)]
    if missing:
        raise ValueError("Missing interpreted dimensions: " + ", ".join(missing))

    width = 38.0
    height = 35.0
    slot_depth_from_right = 15.0
    slot_x = width - slot_depth_from_right  # 23
    slot_height = 19.0
    lower_arm = (height - slot_height) / 2  # 8
    upper_slot_y = lower_arm + slot_height  # 27

    left_hole_x = width - 30.0  # 8
    hole_spacing_y = 27.0
    bottom_hole_y = (height - hole_spacing_y) / 2  # 4
    top_hole_y = bottom_hole_y + hole_spacing_y  # 31
    right_hole_x = width - 7.5  # 30.5
    right_hole_y = height / 2  # 17.5
    holes = [(left_hole_x, top_hole_y), (left_hole_x, bottom_hole_y), (right_hole_x, right_hole_y)]

    doc = ezdxf.new("R2018", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1
    doc.layers.add("PROFILE", color=7, lineweight=35)
    doc.layers.add("THREAD_MAJOR", color=1, lineweight=35)
    doc.layers.add("THREAD_MINOR", color=6, lineweight=18)
    doc.layers.add("CENTER", color=3, linetype="CENTER")
    doc.layers.add("DIMENSIONS", color=2)
    msp = doc.modelspace()

    profile = [
        (0, height),
        (width, height),
        (width, 0),
        (0, 0),
        (0, lower_arm),
        (slot_x, lower_arm),
        (slot_x, upper_slot_y),
        (0, upper_slot_y),
    ]
    msp.add_lwpolyline(profile, close=True, dxfattribs={"layer": "PROFILE"})

    # M4 coarse-thread symbolic representation: 4.0 mm major diameter and
    # 3.3 mm nominal tapping diameter.
    for center in holes:
        msp.add_circle(center, 2.0, dxfattribs={"layer": "THREAD_MAJOR"})
        msp.add_circle(center, 1.65, dxfattribs={"layer": "THREAD_MINOR"})
        add_center_mark(msp, center)

    dim = {"dimtxt": 0.8, "dimasz": 0.6, "dimexo": 0.3}
    dim_layer = {"layer": "DIMENSIONS"}
    msp.add_linear_dim(base=(19, -5), p1=(0, 0), p2=(38, 0), angle=0, override=dim, dxfattribs=dim_layer).render()
    msp.add_linear_dim(base=(43, 17.5), p1=(38, 0), p2=(38, 35), angle=90, override=dim, dxfattribs=dim_layer).render()
    msp.add_linear_dim(base=(23, 43), p1=(8, 35), p2=(38, 35), angle=0, override=dim, dxfattribs=dim_layer).render()
    msp.add_linear_dim(base=(34.25, 40), p1=(30.5, 35), p2=(38, 35), angle=0, override=dim, dxfattribs=dim_layer).render()
    msp.add_linear_dim(base=(30.5, -2.5), p1=(23, 0), p2=(38, 0), angle=0, override=dim, dxfattribs=dim_layer).render()
    msp.add_linear_dim(base=(-5, 17.5), p1=(0, 8), p2=(0, 27), angle=90, text="19 +0.20/+0.10", override=dim, dxfattribs=dim_layer).render()
    msp.add_linear_dim(base=(-8, 17.5), p1=(8, 4), p2=(8, 31), angle=90, override=dim, dxfattribs=dim_layer).render()

    for center in holes:
        msp.add_diameter_dim(
            center=center,
            radius=2.0,
            angle=45,
            text="M4",
            override=dim,
            dxfattribs=dim_layer,
        ).render()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(args.output)

    report = {
        "unit": "mm",
        "source_relations": str(args.relations.resolve()),
        "profile_vertices": profile,
        "slot": {"end_x": slot_x, "y_min": lower_arm, "y_max": upper_slot_y},
        "threaded_holes": [{"thread": "M4", "center": center} for center in holes],
        "note": "Main orthographic view only; topology inferred from the visible contour.",
    }
    report_path = args.output.with_name("reconstruction_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DXF: {args.output.resolve()}")
    print(f"Report: {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
