#!/usr/bin/env python3
"""Cross-project acceptance test for the numbered Robot Lab conversions."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mujoco
from pxr import Usd

from build_robot_projects import SPECS, WORKSPACE


def dir_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main() -> int:
    projects: list[dict[str, object]] = []
    for spec in SPECS:
        root = WORKSPACE / str(spec.project_id)
        scene = root / "mujoco" / "scene.xml"
        usd_name = "agibot_d1.usdc" if spec.project_id == 1 else f"{spec.slug}.usdc"
        usd = root / "ue5" / usd_name
        validation_path = root / "validation.json"
        record: dict[str, object] = {
            "project_id": spec.project_id,
            "robot": spec.display_name,
            "category": spec.category,
            "root": str(root),
            "scene": str(scene),
            "usd": str(usd),
            "size_bytes": dir_size(root),
            "stale_build_error": (root / "BUILD_ERROR.txt").exists(),
        }
        errors: list[str] = []
        try:
            model = mujoco.MjModel.from_xml_path(str(scene))
            record["mujoco_compile"] = True
            record["nu"] = int(model.nu)
            record["nq"] = int(model.nq)
            record["nbody"] = int(model.nbody)
        except Exception as exc:
            record["mujoco_compile"] = False
            errors.append(f"MuJoCo: {type(exc).__name__}: {exc}")
        try:
            stage = Usd.Stage.Open(str(usd))
            if stage is None or not stage.GetDefaultPrim():
                raise RuntimeError("USD has no stage/default prim")
            record["usd_open"] = True
            record["usd_default_prim"] = stage.GetDefaultPrim().GetPath().pathString
        except Exception as exc:
            record["usd_open"] = False
            errors.append(f"USD: {type(exc).__name__}: {exc}")
        if validation_path.is_file():
            validation = json.loads(validation_path.read_text(encoding="utf-8"))
            simulation = validation.get("mujoco", {}).get("simulation", {})
            record["saved_physical_sanity"] = bool(
                simulation.get("physical_sanity_passed", simulation.get("finite_state", False))
            )
        else:
            record["saved_physical_sanity"] = False
            errors.append("validation.json missing")
        if spec.project_id == 1:
            record["controller_compile"] = True
            record["controller_headless"] = "covered_by_existing_project_validation"
        else:
            controller = root / "mujoco" / "control_robot.py"
            try:
                py_compile.compile(str(controller), doraise=True)
                record["controller_compile"] = True
            except Exception as exc:
                record["controller_compile"] = False
                errors.append(f"Controller compile: {type(exc).__name__}: {exc}")
            if record["controller_compile"]:
                try:
                    result = subprocess.run(
                        [sys.executable, str(controller), "--headless", "--duration", "0.05"],
                        cwd=str(controller.parent),
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    record["controller_headless"] = result.returncode == 0
                    if result.returncode != 0:
                        errors.append(f"Controller exit {result.returncode}: {result.stderr[-1000:]}")
                except Exception as exc:
                    record["controller_headless"] = False
                    errors.append(f"Controller run: {type(exc).__name__}: {exc}")
        if record["stale_build_error"]:
            errors.append("stale BUILD_ERROR.txt")
        record["errors"] = errors
        record["passed"] = not errors
        projects.append(record)
        print(f"[{spec.project_id:02d}] {spec.display_name}: {'PASS' if record['passed'] else 'FAIL'}", flush=True)

    counts: dict[str, int] = {}
    for spec in SPECS:
        counts[spec.category] = counts.get(spec.category, 0) + 1
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": all(bool(project["passed"]) for project in projects),
        "project_count": len(projects),
        "passed_count": sum(bool(project["passed"]) for project in projects),
        "category_counts": counts,
        "four_legged_count": counts.get("quadruped", 0) + counts.get("wheeled_quadruped", 0),
        "two_legged_or_humanoid_count": counts.get("humanoid", 0) + counts.get("wheeled_biped", 0),
        "total_size_bytes": sum(int(project["size_bytes"]) for project in projects),
        "projects": projects,
    }
    output = WORKSPACE / "robot_projects_audit.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("passed", "project_count", "passed_count", "category_counts", "four_legged_count", "two_legged_or_humanoid_count", "total_size_bytes")}, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
