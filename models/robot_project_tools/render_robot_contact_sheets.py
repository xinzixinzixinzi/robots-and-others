#!/usr/bin/env python3
"""Render every numbered project's ready keyframe and build contact sheets."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw, ImageFont

from build_robot_projects import SPECS, WORKSPACE


WIDTH, HEIGHT = 480, 360


def render_one(project_id: int) -> Image.Image:
    scene = WORKSPACE / str(project_id) / "mujoco" / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    try:
        camera = "overview" if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overview") >= 0 else None
        renderer.update_scene(data, camera=camera)
        pixels = renderer.render()
        return Image.fromarray(pixels)
    finally:
        renderer.close()


def main() -> int:
    audit_dir = WORKSPACE / "robot_visual_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    tiles: list[Image.Image] = []
    records: list[dict[str, object]] = []
    for spec in SPECS:
        print(f"[{spec.project_id:02d}] render {spec.display_name}", flush=True)
        try:
            image = render_one(spec.project_id)
            output_dir = WORKSPACE / str(spec.project_id) / "mujoco" / "renders"
            output_dir.mkdir(parents=True, exist_ok=True)
            output = output_dir / "ready.png"
            image.save(output)
            passed = image.getbbox() is not None
            error = None
        except Exception as exc:
            image = Image.new("RGB", (WIDTH, HEIGHT), "#3b0a0a")
            ImageDraw.Draw(image).text((20, 80), f"RENDER ERROR\n{type(exc).__name__}\n{str(exc)[:120]}", fill="white", font=font)
            output = None
            passed = False
            error = f"{type(exc).__name__}: {exc}"
        canvas = Image.new("RGB", (WIDTH, HEIGHT + 34), "#111827")
        canvas.paste(image, (0, 34))
        ImageDraw.Draw(canvas).text((10, 7), f"{spec.project_id:02d}  {spec.display_name}", fill="white", font=font)
        tiles.append(canvas)
        records.append({"project_id": spec.project_id, "robot": spec.display_name, "passed": passed, "output": str(output) if output else None, "error": error})

    sheet_paths: list[str] = []
    per_sheet, columns = 12, 4
    tile_w, tile_h = WIDTH, HEIGHT + 34
    for sheet_index, start in enumerate(range(0, len(tiles), per_sheet), 1):
        group = tiles[start : start + per_sheet]
        rows = (len(group) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_w, rows * tile_h), "#020617")
        for index, tile in enumerate(group):
            sheet.paste(tile, ((index % columns) * tile_w, (index // columns) * tile_h))
        sheet_path = audit_dir / f"robots_ready_sheet_{sheet_index}.png"
        sheet.save(sheet_path)
        sheet_paths.append(str(sheet_path))
    payload = {"passed": all(record["passed"] for record in records), "records": records, "contact_sheets": sheet_paths}
    (audit_dir / "render_audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"passed": payload["passed"], "contact_sheets": sheet_paths}, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
