from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import ezdxf


DEFAULT_RELATIONS = Path("outputs/vlm_sample_1/relations.json")
DEFAULT_OUTPUT = Path("outputs/dxf_sample_1/reconstructed_part.dxf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a millimetre-scale DXF from interpreted drawing dimensions."
    )
    parser.add_argument("--relations", type=Path, default=DEFAULT_RELATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def first_value(dimensions: list[dict], kind: str) -> float:
    for item in dimensions:
        if item.get("type") == kind and item.get("nominal_value") is not None:
            return float(item["nominal_value"])
    raise ValueError(f"Missing required {kind} dimension")


def diameter_data(dimensions: list[dict]) -> tuple[float, float | None, float | None]:
    candidates = [
        item
        for item in dimensions
        if item.get("type") == "diameter"
        or "10" in str(item.get("corrected_text", ""))
        and item.get("type") == "tolerance_only"
    ]
    if not candidates:
        raise ValueError("Missing diameter dimension")
    item = candidates[0]
    return (
        float(item["nominal_value"]),
        item.get("upper_tolerance"),
        item.get("lower_tolerance"),
    )


def add_outer_profile(msp, width: float, height: float, radius: float) -> None:
    half_w = width / 2
    half_h = height / 2
    if radius <= max(half_w, half_h):
        raise ValueError("Outer radius must exceed both half-width and half-height")

    x_at_top = math.sqrt(radius**2 - half_h**2)
    y_at_side = math.sqrt(radius**2 - half_w**2)
    angle_side = math.degrees(math.atan2(y_at_side, half_w))
    angle_top = math.degrees(math.atan2(half_h, x_at_top))
    attrs = {"layer": "PROFILE"}

    msp.add_line((-x_at_top, half_h), (x_at_top, half_h), dxfattribs=attrs)
    msp.add_line((-x_at_top, -half_h), (x_at_top, -half_h), dxfattribs=attrs)
    msp.add_line((-half_w, -y_at_side), (-half_w, y_at_side), dxfattribs=attrs)
    msp.add_line((half_w, -y_at_side), (half_w, y_at_side), dxfattribs=attrs)

    msp.add_arc((0, 0), radius, angle_side, angle_top, dxfattribs=attrs)
    msp.add_arc((0, 0), radius, 180 - angle_top, 180 - angle_side, dxfattribs=attrs)
    msp.add_arc((0, 0), radius, 180 + angle_side, 180 + angle_top, dxfattribs=attrs)
    msp.add_arc((0, 0), radius, 360 - angle_top, 360 - angle_side, dxfattribs=attrs)


def main() -> int:
    args = parse_args()
    payload = json.loads(args.relations.read_text(encoding="utf-8"))
    dimensions = payload["dimensions"]
    width = first_value(dimensions, "linear_horizontal")
    height = first_value(dimensions, "linear_vertical")
    outer_radius = first_value(dimensions, "radius")
    hole_diameter, upper_tol, lower_tol = diameter_data(dimensions)

    doc = ezdxf.new("R2018", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1
    doc.layers.add("PROFILE", color=7, lineweight=35)
    doc.layers.add("HOLE", color=1, lineweight=35)
    doc.layers.add("CENTER", color=3, linetype="CENTER")
    doc.layers.add("DIMENSIONS", color=2)
    msp = doc.modelspace()

    add_outer_profile(msp, width, height, outer_radius)
    msp.add_circle((0, 0), hole_diameter / 2, dxfattribs={"layer": "HOLE"})
    msp.add_line((-6, 0), (6, 0), dxfattribs={"layer": "CENTER"})
    msp.add_line((0, -6), (0, 6), dxfattribs={"layer": "CENTER"})

    dim_override = {"dimtxt": 0.7, "dimasz": 0.5, "dimexo": 0.3}
    msp.add_linear_dim(
        base=(0, -11),
        p1=(-width / 2, -height / 2),
        p2=(width / 2, -height / 2),
        angle=0,
        override=dim_override,
        dxfattribs={"layer": "DIMENSIONS"},
    ).render()
    msp.add_linear_dim(
        base=(-11, 0),
        p1=(-width / 2, -height / 2),
        p2=(-width / 2, height / 2),
        angle=90,
        override=dim_override,
        dxfattribs={"layer": "DIMENSIONS"},
    ).render()

    tol_text = f"%%c{hole_diameter:g}"
    if upper_tol is not None and lower_tol is not None:
        tol_text += f"  +{float(upper_tol):g}/+{float(lower_tol):g}"
    msp.add_diameter_dim(
        center=(0, 0),
        radius=hole_diameter / 2,
        angle=65,
        text=tol_text,
        override=dim_override,
        dxfattribs={"layer": "DIMENSIONS"},
    ).render()
    # Use a real radial DIMENSION instead of a detached text and line. FreeCAD
    # can then import the arrow, leader, and R9.5 label as one annotation.
    msp.add_radius_dim(
        center=(0, 0),
        radius=outer_radius,
        angle=225,
        location=(-10.5, -10),
        text=f"R{outer_radius:g}",
        override=dim_override,
        dxfattribs={"layer": "DIMENSIONS"},
    ).render()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(args.output)
    print(f"DXF: {args.output.resolve()}")
    print(
        f"Geometry: {width:g} x {height:g} mm, outer R{outer_radius:g}, "
        f"hole diameter {hole_diameter:g} mm"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
