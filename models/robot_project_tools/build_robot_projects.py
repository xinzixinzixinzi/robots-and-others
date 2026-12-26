#!/usr/bin/env python3
"""Build numbered MuJoCo and UE5 projects from Robot Lab URDF assets.

The source repository is treated as immutable.  Each generated project owns a
copy of the meshes needed by MuJoCo, an embedded rigid-link USD for UE5, a
joint map, a small generic joint-control dashboard, and validation metadata.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import sys
import textwrap
import time
import traceback
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np
import trimesh
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt


WORKSPACE = Path(__file__).resolve().parent.parent
ROBOT_LAB_ROOT = WORKSPACE / "robot_lab-main" / "robot_lab-main"
ROBOTS_ROOT = ROBOT_LAB_ROOT / "source" / "robot_lab" / "data" / "Robots"
ASSET_CONFIG_ROOT = ROBOT_LAB_ROOT / "source" / "robot_lab" / "robot_lab" / "assets"
PYTHON_EXE = WORKSPACE / ".venv-mujoco" / "Scripts" / "python.exe"


@dataclass(frozen=True)
class ModelSpec:
    project_id: int
    slug: str
    display_name: str
    vendor: str
    category: str
    urdf_rel: str
    config_file: str
    pose_symbol: str
    balance_assist: bool = False


SPECS = (
    ModelSpec(1, "agibot_d1", "Agibot D1", "agibot", "quadruped", r"agibot\d1\urdf\edu.urdf", "agibot.py", "AGIBOT_D1_CFG"),
    ModelSpec(2, "booster_t1", "Booster T1", "booster", "humanoid", r"booster\t1_description\urdf\robot.urdf", "booster.py", "BOOSTER_T1_CFG", True),
    ModelSpec(3, "ddt_tita", "DDT TITA", "ddt", "wheeled_biped", r"ddt\tita_description\urdf\tita.urdf", "ddtrobot.py", "DDTROBOT_TITA_CFG", True),
    ModelSpec(4, "deeprobotics_lite3", "DeepRobotics Lite3", "deeprobotics", "quadruped", r"deeprobotics\lite3_description\urdf\lite3.urdf", "deeprobotics.py", "DEEPROBOTICS_LITE3_CFG"),
    ModelSpec(5, "deeprobotics_m20", "DeepRobotics M20", "deeprobotics", "wheeled_quadruped", r"deeprobotics\m20_description\urdf\m20.urdf", "deeprobotics.py", "DEEPROBOTICS_M20_CFG"),
    ModelSpec(6, "fftai_gr1t1", "Fourier GR1T1", "fftai", "humanoid", r"fftai\gr1t1_description\urdf\GR1T1.urdf", "fftai.py", "FFTAI_GR1T1_CFG", True),
    ModelSpec(7, "fftai_gr1t2", "Fourier GR1T2", "fftai", "humanoid", r"fftai\gr1t2_description\urdf\GR1T2.urdf", "fftai.py", "FFTAI_GR1T1_CFG", True),
    ModelSpec(8, "magiclab_magicbot_gen1", "MagicLab MagicBot Gen1", "magiclab", "humanoid", r"magiclab\magicbot-Gen1\urdf\MAGICBOT.urdf", "magiclab.py", "MAGICLAB_BOT_GEN1_CFG", True),
    ModelSpec(9, "magiclab_magicbot_z1", "MagicLab MagicBot Z1", "magiclab", "humanoid", r"magiclab\magicbot-Z1\urdf\MagicBotZ1.urdf", "magiclab.py", "MAGICLAB_BOT_Z1_CFG", True),
    ModelSpec(10, "magiclab_magicdog", "MagicLab MagicDog", "magiclab", "quadruped", r"magiclab\magicdog\urdf\magicdog.urdf", "magiclab.py", "MAGICDOG_CFG"),
    ModelSpec(11, "magiclab_magicdog_w", "MagicLab MagicDog-W", "magiclab", "wheeled_quadruped", r"magiclab\magicdog_w\urdf\magicdog_w.urdf", "magiclab.py", "MAGICDOG_W_CFG"),
    ModelSpec(12, "openloong_loong", "OpenLoong Loong", "openloong", "humanoid", r"openloong\loong_description\urdf\loong.urdf", "openloong.py", "OPENLOONG_LOONG_CFG", True),
    ModelSpec(13, "roboparty_atom01", "RoboParty Atom01", "roboparty", "humanoid", r"roboparty\atom01_description\urdf\atom01.urdf", "roboparty.py", "ATOM01_CFG", True),
    ModelSpec(14, "robotera_xbot", "RobotEra XBot", "robotera", "humanoid", r"robotera\xbot_description\urdf\robot.urdf", "robotera.py", "ROBOTERA_XBOT_CFG", True),
    ModelSpec(15, "unitree_a1", "Unitree A1", "unitree", "quadruped", r"unitree\a1_description\urdf\a1.urdf", "unitree.py", "UNITREE_A1_CFG"),
    ModelSpec(16, "unitree_b2", "Unitree B2", "unitree", "quadruped", r"unitree\b2_description\urdf\b2_description.urdf", "unitree.py", "UNITREE_B2_CFG"),
    ModelSpec(17, "unitree_b2w", "Unitree B2-W", "unitree", "wheeled_quadruped", r"unitree\b2w_description\urdf\b2w_description.urdf", "unitree.py", "UNITREE_B2W_CFG"),
    ModelSpec(18, "unitree_g1_29dof", "Unitree G1 29-DoF", "unitree", "humanoid", r"unitree\g1_description\urdf\g1_29dof_rev_1_0.urdf", "unitree.py", "UNITREE_G1_29DOF_CFG", True),
    ModelSpec(19, "unitree_go2", "Unitree Go2", "unitree", "quadruped", r"unitree\go2_description\urdf\go2_description.urdf", "unitree.py", "UNITREE_GO2_CFG"),
    ModelSpec(20, "unitree_go2w", "Unitree Go2-W", "unitree", "wheeled_quadruped", r"unitree\go2w_description\urdf\go2w_description.urdf", "unitree.py", "UNITREE_GO2W_CFG"),
    ModelSpec(21, "zsibot_zsl1", "ZsiBot ZSL-1", "zsibot", "quadruped", r"zsibot\zsl1_description\urdf\zsl1.urdf", "zsibot.py", "ZSIBOT_ZSL1_CFG"),
    ModelSpec(22, "zsibot_zsl1w", "ZsiBot ZSL-1W", "zsibot", "wheeled_quadruped", r"zsibot\zsl1w_description\urdf\zsl1w.urdf", "zsibot.py", "ZSIBOT_ZSL1W_CFG"),
)


@dataclass(frozen=True)
class Origin:
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]


@dataclass(frozen=True)
class JointInfo:
    name: str
    joint_type: str
    parent: str
    child: str
    origin: Origin
    axis: tuple[float, float, float]
    lower: float | None
    upper: float | None
    effort: float
    damping: float
    friction: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=int, action="append", help="Project id to build; repeatable. Default: 2-22")
    parser.add_argument("--list", action="store_true", help="Print the deterministic id mapping and exit")
    parser.add_argument("--include-one", action="store_true", help="Also rebuild project 1 instead of preserving the proven case")
    return parser.parse_args()


def parse_vector(text: str | None, length: int, default: Iterable[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in (text.split() if text and text.strip() else default))
    if len(values) != length:
        raise ValueError(f"Expected {length} values, received {values}")
    return values


def parse_origin(element: ET.Element | None) -> Origin:
    if element is None:
        return Origin((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return Origin(
        parse_vector(element.get("xyz"), 3, (0.0, 0.0, 0.0)),
        parse_vector(element.get("rpy"), 3, (0.0, 0.0, 0.0)),
    )


def rpy_to_quat(rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def fmt(values: Iterable[float]) -> str:
    return " ".join(f"{float(value):.10g}" for value in values)


def add_pose_attributes(attributes: dict[str, str], origin: Origin) -> None:
    if any(abs(value) > 1e-14 for value in origin.xyz):
        attributes["pos"] = fmt(origin.xyz)
    if any(abs(value) > 1e-14 for value in origin.rpy):
        attributes["quat"] = fmt(rpy_to_quat(origin.rpy))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_xml(path: Path, root: ET.Element) -> None:
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def nested_call_keyword(call: ast.Call, name: str) -> ast.AST:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    raise KeyError(name)


def extract_robot_lab_pose(spec: ModelSpec) -> tuple[float, dict[str, float]]:
    config_path = ASSET_CONFIG_ROOT / spec.config_file
    tree = ast.parse(config_path.read_text(encoding="utf-8"), filename=str(config_path))
    articulation: ast.Call | None = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == spec.pose_symbol for target in node.targets):
            if isinstance(node.value, ast.Call):
                articulation = node.value
                break
    if articulation is None:
        raise ValueError(f"Unable to find {spec.pose_symbol} in {config_path}")
    init_node = nested_call_keyword(articulation, "init_state")
    if not isinstance(init_node, ast.Call):
        raise TypeError(f"init_state for {spec.pose_symbol} is not a call")
    position = ast.literal_eval(nested_call_keyword(init_node, "pos"))
    joint_patterns = ast.literal_eval(nested_call_keyword(init_node, "joint_pos"))
    return float(position[2]), {str(pattern): float(value) for pattern, value in joint_patterns.items()}


def parse_robot(urdf_path: Path) -> tuple[dict[str, ET.Element], list[JointInfo], str]:
    robot = ET.parse(urdf_path).getroot()
    if robot.tag != "robot":
        raise ValueError(f"Not a URDF robot: {urdf_path}")
    links = {link.get("name"): link for link in robot.findall("link")}
    if None in links:
        raise ValueError("Every URDF link must be named")
    joints: list[JointInfo] = []
    child_links: set[str] = set()
    for node in robot.findall("joint"):
        name = node.get("name")
        joint_type = node.get("type")
        parent_node, child_node = node.find("parent"), node.find("child")
        if not name or not joint_type or parent_node is None or child_node is None:
            raise ValueError("URDF joint missing name/type/parent/child")
        parent, child = parent_node.get("link"), child_node.get("link")
        if not parent or not child:
            raise ValueError(f"URDF joint {name} has an empty parent or child")
        limit = node.find("limit")
        dynamics = node.find("dynamics")
        lower = float(limit.get("lower")) if limit is not None and limit.get("lower") else None
        upper = float(limit.get("upper")) if limit is not None and limit.get("upper") else None
        effort = float(limit.get("effort")) if limit is not None and limit.get("effort") else 50.0
        axis_node = node.find("axis")
        joints.append(
            JointInfo(
                name=name,
                joint_type=joint_type,
                parent=parent,
                child=child,
                origin=parse_origin(node.find("origin")),
                axis=parse_vector(axis_node.get("xyz") if axis_node is not None else None, 3, (1.0, 0.0, 0.0)),
                lower=lower,
                upper=upper,
                effort=max(abs(effort), 0.001),
                damping=float(dynamics.get("damping", "0")) if dynamics is not None else 0.0,
                friction=float(dynamics.get("friction", "0")) if dynamics is not None else 0.0,
            )
        )
        child_links.add(child)
    roots = sorted(set(links) - child_links)
    if len(roots) != 1:
        raise ValueError(f"Expected one root link, found {roots}")
    return links, joints, roots[0]


def invalid_source_inertias(links: dict[str, ET.Element]) -> list[str]:
    """Return links whose URDF inertia is not a physically valid tensor."""
    invalid: list[str] = []
    for name, link in links.items():
        inertial = link.find("inertial")
        if inertial is None:
            continue
        inertia = inertial.find("inertia")
        mass_node = inertial.find("mass")
        if inertia is None or mass_node is None:
            invalid.append(name)
            continue
        matrix = np.array(
            [
                [float(inertia.get("ixx")), float(inertia.get("ixy")), float(inertia.get("ixz"))],
                [float(inertia.get("ixy")), float(inertia.get("iyy")), float(inertia.get("iyz"))],
                [float(inertia.get("ixz")), float(inertia.get("iyz")), float(inertia.get("izz"))],
            ],
            dtype=float,
        )
        principal = np.linalg.eigvalsh(matrix)
        tolerance = max(1e-12, float(np.max(np.abs(principal))) * 1e-9)
        if (
            float(mass_node.get("value")) <= 1e-8
            or not np.all(np.isfinite(principal))
            or principal[0] <= 0
            or principal[2] > principal[0] + principal[1] + tolerance
        ):
            invalid.append(name)
    return invalid


def resolve_mesh(urdf_path: Path, filename: str) -> Path:
    normalized = filename.replace("\\", "/")
    model_dir = urdf_path.parent.parent
    candidates: list[Path] = []
    if normalized.startswith("package://"):
        package_path = normalized[len("package://") :]
        package, _, relative = package_path.partition("/")
        ancestor = urdf_path.parent
        while ancestor.parent != ancestor and ancestor.name != package:
            ancestor = ancestor.parent
        if ancestor.name == package:
            candidates.append(ancestor / relative)
        candidates.append(model_dir / relative)
    elif normalized.startswith("file://"):
        candidates.append(Path(normalized[len("file://") :]))
    else:
        candidates.extend((urdf_path.parent / normalized, model_dir / normalized))
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Unable to resolve {filename!r} from {urdf_path}; tried {candidates}")


def geometry_mesh_nodes(links: dict[str, ET.Element]) -> list[ET.Element]:
    result: list[ET.Element] = []
    for link in links.values():
        for element in list(link.findall("visual")) + list(link.findall("collision")):
            mesh = element.find("geometry/mesh")
            if mesh is not None:
                result.append(mesh)
    return result


def load_mesh(path: Path, cache: dict[Path, trimesh.Trimesh]) -> trimesh.Trimesh:
    resolved = path.resolve()
    if resolved in cache:
        return cache[resolved]
    loaded = trimesh.load(resolved, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_mesh()
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh data from {resolved}: {type(loaded)!r}")
    if loaded.faces.ndim != 2 or loaded.faces.shape[1] != 3:
        raise ValueError(f"Mesh is not triangulated: {resolved}")
    loaded.remove_unreferenced_vertices()
    cache[resolved] = loaded
    return loaded


def safe_stem(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_]+", "_", path.stem).strip("_") or "mesh"
    return stem[:56]


def prepare_mujoco_meshes(
    urdf_path: Path,
    links: dict[str, ET.Element],
    assets_dir: Path,
    cache: dict[Path, trimesh.Trimesh],
) -> tuple[dict[Path, str], dict[Path, dict[str, object]]]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    source_paths: dict[Path, str] = {}
    records: dict[Path, dict[str, object]] = {}
    for node in geometry_mesh_nodes(links):
        filename = node.get("filename")
        if not filename:
            raise ValueError("URDF mesh is missing filename")
        source = resolve_mesh(urdf_path, filename)
        if source in source_paths:
            continue
        suffix = hashlib.sha1(str(source).encode("utf-8")).hexdigest()[:8]
        mesh = load_mesh(source, cache)
        output_ext = ".obj" if len(mesh.faces) > 190_000 else ".stl"
        output_name = f"{safe_stem(source)}_{suffix}{output_ext}"
        output_path = assets_dir / output_name
        mesh.export(output_path, file_type=output_ext.lstrip("."))
        source_paths[source] = output_name
        records[source] = {
            "source": str(source),
            "output": output_name,
            "source_format": source.suffix.lower(),
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.faces)),
            "bounds_min": [float(value) for value in mesh.bounds[0]],
            "bounds_max": [float(value) for value in mesh.bounds[1]],
        }
    return source_paths, records


def material_rgba(visual: ET.Element) -> tuple[float, float, float, float]:
    color = visual.find("material/color")
    return parse_vector(color.get("rgba") if color is not None else None, 4, (0.72, 0.74, 0.78, 1.0))


def add_mjcf_inertial(body: ET.Element, link: ET.Element) -> bool:
    inertial = link.find("inertial")
    if inertial is None:
        return False
    mass_node, inertia_node = inertial.find("mass"), inertial.find("inertia")
    if mass_node is None or inertia_node is None:
        raise ValueError(f"Incomplete inertial on {link.get('name')}")
    mass = float(mass_node.get("value"))
    # Several source URDFs use 1e-15 to 1e-12 kg as fixed-link placeholders.
    # MuJoCo rejects the corresponding near-zero inertia, so treat it as the intended
    # massless fixed link and let fusestatic merge it into its parent.
    if mass <= 1e-8:
        return False
    ixx = float(inertia_node.get("ixx"))
    iyy = float(inertia_node.get("iyy"))
    izz = float(inertia_node.get("izz"))
    ixy = float(inertia_node.get("ixy"))
    ixz = float(inertia_node.get("ixz"))
    iyz = float(inertia_node.get("iyz"))
    inertia_matrix = np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
        dtype=float,
    )
    principal, axes = np.linalg.eigh(inertia_matrix)
    tolerance = max(1e-12, float(np.max(np.abs(principal))) * 1e-9)
    invalid = (
        not np.all(np.isfinite(principal))
        or principal[0] <= 0
        or principal[2] > principal[0] + principal[1] + tolerance
    )
    if invalid:
        inertia_floor = max(1e-10, mass * 1e-8, float(np.max(np.abs(principal))) * 1e-8)
        principal = np.maximum(np.nan_to_num(principal, nan=inertia_floor), inertia_floor)
        order = np.argsort(principal)
        principal = principal[order]
        axes = axes[:, order]
        if principal[2] >= principal[0] + principal[1]:
            principal[2] = (principal[0] + principal[1]) * 0.999
        inertia_matrix = axes @ np.diag(principal) @ axes.T
        ixx, iyy, izz = (float(inertia_matrix[index, index]) for index in range(3))
        ixy, ixz, iyz = float(inertia_matrix[0, 1]), float(inertia_matrix[0, 2]), float(inertia_matrix[1, 2])
    origin = parse_origin(inertial.find("origin"))
    attributes = {
        "mass": f"{mass:.10g}",
        "pos": fmt(origin.xyz),
        "fullinertia": fmt(
            (
                ixx,
                iyy,
                izz,
                ixy,
                ixz,
                iyz,
            )
        ),
    }
    if any(abs(value) > 1e-14 for value in origin.rpy):
        attributes["quat"] = fmt(rpy_to_quat(origin.rpy))
    ET.SubElement(body, "inertial", attributes)
    return True


def mesh_scale(mesh_node: ET.Element) -> tuple[float, float, float]:
    return parse_vector(mesh_node.get("scale"), 3, (1.0, 1.0, 1.0))


def geometry_key(geometry: ET.Element, urdf_path: Path) -> tuple[Path, tuple[float, float, float]] | None:
    mesh = geometry.find("mesh")
    if mesh is None:
        return None
    filename = mesh.get("filename")
    if not filename:
        raise ValueError("Mesh geometry is missing filename")
    return resolve_mesh(urdf_path, filename), mesh_scale(mesh)


def primitive_geometry_attributes(geometry: ET.Element) -> dict[str, str]:
    box = geometry.find("box")
    if box is not None:
        size = parse_vector(box.get("size"), 3, (0.0, 0.0, 0.0))
        return {"type": "box", "size": fmt(value / 2.0 for value in size)}
    sphere = geometry.find("sphere")
    if sphere is not None:
        return {"type": "sphere", "size": sphere.get("radius", "0")}
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        radius = float(cylinder.get("radius", "0"))
        length = float(cylinder.get("length", "0"))
        return {"type": "cylinder", "size": fmt((radius, length / 2.0))}
    raise ValueError("Unsupported URDF primitive geometry")


def is_wheel_joint(joint: JointInfo) -> bool:
    name = joint.name.lower()
    return joint.joint_type == "continuous" or "wheel_joint" in name or "foot_joint" in name and joint.lower is None


def targets_from_patterns(joints: list[JointInfo], patterns: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    result = {joint.name: 0.0 for joint in joints if joint.joint_type != "fixed"}
    warnings: list[str] = []
    for pattern, value in patterns.items():
        compiled = re.compile(pattern)
        matched = [name for name in result if compiled.fullmatch(name)]
        for name in matched:
            result[name] = value
        if not matched and pattern != ".*":
            warnings.append(f"Robot Lab pose pattern matched no joint: {pattern}")
    for joint in joints:
        if joint.name not in result or is_wheel_joint(joint):
            continue
        value = result[joint.name]
        if joint.lower is not None and value < joint.lower:
            warnings.append(f"Clamped {joint.name} from {value} to lower limit {joint.lower}")
            result[joint.name] = joint.lower
        if joint.upper is not None and value > joint.upper:
            warnings.append(f"Clamped {joint.name} from {value} to upper limit {joint.upper}")
            result[joint.name] = joint.upper
    return result, warnings


def build_mjcf(
    spec: ModelSpec,
    urdf_path: Path,
    links: dict[str, ET.Element],
    joints: list[JointInfo],
    root_link: str,
    root_height: float,
    targets: dict[str, float],
    mesh_outputs: dict[Path, str],
    output_dir: Path,
) -> tuple[Path, Path, list[str], list[str]]:
    root = ET.Element("mujoco", {"model": spec.slug})
    root.append(ET.Comment(f"Generated from {spec.display_name} Robot Lab URDF. Source inertials and joint limits retained."))
    ET.SubElement(
        root,
        "compiler",
        {
            "angle": "radian",
            "meshdir": "assets",
            "autolimits": "true",
            "inertiafromgeom": "false",
            "fusestatic": "true",
            "balanceinertia": "true",
        },
    )
    ET.SubElement(root, "option", {"timestep": "0.002", "integrator": "implicitfast", "cone": "elliptic"})
    ET.SubElement(root, "statistic", {"center": f"0 0 {root_height * 0.55:.6g}", "extent": f"{max(0.8, root_height * 1.7):.6g}"})
    defaults = ET.SubElement(root, "default")
    robot_defaults = ET.SubElement(defaults, "default", {"class": "robot"})
    ET.SubElement(robot_defaults, "joint", {"frictionloss": "0"})
    ET.SubElement(robot_defaults, "geom", {"margin": "0.001", "condim": "4"})
    visual_defaults = ET.SubElement(robot_defaults, "default", {"class": "visual"})
    ET.SubElement(visual_defaults, "geom", {"contype": "0", "conaffinity": "0", "group": "2", "density": "0"})
    collision_defaults = ET.SubElement(robot_defaults, "default", {"class": "collision"})
    ET.SubElement(collision_defaults, "geom", {"contype": "1", "conaffinity": "0", "group": "3", "rgba": "0.2 0.55 0.25 0.15"})

    asset = ET.SubElement(root, "asset")
    mesh_asset_names: dict[tuple[Path, tuple[float, float, float]], str] = {}
    for node in geometry_mesh_nodes(links):
        filename = node.get("filename")
        if not filename:
            continue
        source = resolve_mesh(urdf_path, filename)
        scale = mesh_scale(node)
        key = (source, scale)
        if key in mesh_asset_names:
            continue
        digest = hashlib.sha1((str(source) + repr(scale)).encode("utf-8")).hexdigest()[:9]
        name = f"mesh_{safe_stem(source)}_{digest}"
        attributes = {"name": name, "file": mesh_outputs[source]}
        if scale != (1.0, 1.0, 1.0):
            attributes["scale"] = fmt(scale)
        ET.SubElement(asset, "mesh", attributes)
        mesh_asset_names[key] = name

    def add_geometries(body: ET.Element, link: ET.Element) -> None:
        link_name = link.get("name")
        for kind, elements in (("visual", link.findall("visual")), ("collision", link.findall("collision"))):
            for index, element in enumerate(elements):
                geometry = element.find("geometry")
                if geometry is None:
                    continue
                key = geometry_key(geometry, urdf_path)
                attributes = (
                    {"type": "mesh", "mesh": mesh_asset_names[key]}
                    if key is not None
                    else primitive_geometry_attributes(geometry)
                )
                attributes.update({"name": f"{link_name}_{kind}_{index}", "class": kind})
                if kind == "visual":
                    attributes["rgba"] = fmt(material_rgba(element))
                add_pose_attributes(attributes, parse_origin(element.find("origin")))
                ET.SubElement(body, "geom", attributes)

    children_by_parent: dict[str, list[JointInfo]] = {}
    for joint in joints:
        children_by_parent.setdefault(joint.parent, []).append(joint)
    worldbody = ET.SubElement(root, "worldbody")
    root_body = ET.SubElement(worldbody, "body", {"name": root_link, "childclass": "robot"})
    ET.SubElement(root_body, "freejoint", {"name": "root_freejoint"})
    add_mjcf_inertial(root_body, links[root_link])
    add_geometries(root_body, links[root_link])
    joint_order: list[str] = []
    skipped_inertials: list[str] = []
    if links[root_link].find("inertial") is None:
        skipped_inertials.append(root_link)

    def add_children(parent_body: ET.Element, parent_link: str) -> None:
        for joint in children_by_parent.get(parent_link, []):
            attributes = {"name": joint.child}
            add_pose_attributes(attributes, joint.origin)
            child_body = ET.SubElement(parent_body, "body", attributes)
            if not add_mjcf_inertial(child_body, links[joint.child]):
                skipped_inertials.append(joint.child)
            if joint.joint_type in {"revolute", "continuous", "prismatic"}:
                joint_attributes = {
                    "name": joint.name,
                    "type": "slide" if joint.joint_type == "prismatic" else "hinge",
                    "axis": fmt(joint.axis),
                    "damping": f"{joint.damping:.10g}",
                    "frictionloss": f"{joint.friction:.10g}",
                    "actuatorfrcrange": fmt((-joint.effort, joint.effort)),
                }
                if joint.joint_type != "continuous" and joint.lower is not None and joint.upper is not None:
                    joint_attributes["range"] = fmt((joint.lower, joint.upper))
                ET.SubElement(child_body, "joint", joint_attributes)
                joint_order.append(joint.name)
            elif joint.joint_type != "fixed":
                raise ValueError(f"Unsupported joint type {joint.joint_type}: {joint.name}")
            add_geometries(child_body, links[joint.child])
            add_children(child_body, joint.child)

    add_children(root_body, root_link)
    joint_by_name = {joint.name: joint for joint in joints}
    actuators = ET.SubElement(root, "actuator")
    actuator_names: list[str] = []
    ctrl_values: list[float] = []
    for name in joint_order:
        joint = joint_by_name[name]
        if is_wheel_joint(joint):
            actuator_name = f"vel_{name}"
            ET.SubElement(
                actuators,
                "velocity",
                {
                    "name": actuator_name,
                    "joint": name,
                    "kv": "4",
                    "ctrllimited": "true",
                    "ctrlrange": "-20 20",
                    "forcelimited": "true",
                    "forcerange": fmt((-joint.effort, joint.effort)),
                },
            )
            ctrl_values.append(0.0)
        else:
            lower = joint.lower if joint.lower is not None else -math.pi
            upper = joint.upper if joint.upper is not None else math.pi
            actuator_name = f"pos_{name}"
            kp = min(180.0, max(35.0, joint.effort * 3.0))
            kv = min(15.0, max(2.0, math.sqrt(kp) * 0.45))
            ET.SubElement(
                actuators,
                "position",
                {
                    "name": actuator_name,
                    "joint": name,
                    "kp": f"{kp:.8g}",
                    "kv": f"{kv:.8g}",
                    "ctrllimited": "true",
                    "ctrlrange": fmt((lower, upper)),
                    "forcelimited": "true",
                    "forcerange": fmt((-joint.effort, joint.effort)),
                },
            )
            ctrl_values.append(targets[name])
        actuator_names.append(actuator_name)

    sensors = ET.SubElement(root, "sensor")
    for name in joint_order:
        ET.SubElement(sensors, "jointpos", {"name": f"sensor_{name}_pos", "joint": name})
        ET.SubElement(sensors, "jointvel", {"name": f"sensor_{name}_vel", "joint": name})
    custom = ET.SubElement(root, "custom")
    ET.SubElement(custom, "numeric", {"name": "robot_lab_root_height_m", "data": f"{root_height:.10g}"})
    ET.SubElement(custom, "text", {"name": "source_urdf", "data": str(urdf_path)})

    qpos = [0.0, 0.0, root_height, 1.0, 0.0, 0.0, 0.0]
    qpos.extend(0.0 if is_wheel_joint(joint_by_name[name]) else targets[name] for name in joint_order)
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", {"name": "stand", "qpos": fmt(qpos), "ctrl": fmt(ctrl_values)})
    if spec.balance_assist:
        equality = ET.SubElement(root, "equality")
        ET.SubElement(
            equality,
            "weld",
            {
                "name": "standing_balance_assist",
                "body1": root_link,
                "relpose": fmt((0.0, 0.0, -root_height, 1.0, 0.0, 0.0, 0.0)),
            },
        )

    robot_path = output_dir / f"{spec.slug}.xml"
    write_xml(robot_path, root)
    scene = ET.Element("mujoco", {"model": f"{spec.slug}_scene"})
    ET.SubElement(scene, "include", {"file": robot_path.name})
    visual = ET.SubElement(scene, "visual")
    ET.SubElement(visual, "headlight", {"diffuse": "0.55 0.58 0.62", "ambient": "0.18 0.2 0.24", "specular": "0.2 0.2 0.2"})
    ET.SubElement(visual, "rgba", {"haze": "0.08 0.1 0.14 1"})
    ET.SubElement(visual, "global", {"azimuth": "135", "elevation": "-20", "offwidth": "1280", "offheight": "720"})
    scene_asset = ET.SubElement(scene, "asset")
    ET.SubElement(scene_asset, "texture", {"type": "skybox", "builtin": "gradient", "rgb1": "0.12 0.15 0.2", "rgb2": "0.025 0.035 0.055", "width": "512", "height": "3072"})
    ET.SubElement(scene_asset, "texture", {"name": "ground_tex", "type": "2d", "builtin": "checker", "rgb1": "0.16 0.18 0.2", "rgb2": "0.22 0.24 0.27", "width": "512", "height": "512"})
    ET.SubElement(scene_asset, "material", {"name": "ground_mat", "texture": "ground_tex", "texrepeat": "8 8", "reflectance": "0.06"})
    scene_world = ET.SubElement(scene, "worldbody")
    ET.SubElement(scene_world, "light", {"pos": "0 0 4", "dir": "0 0 -1", "directional": "true"})
    ET.SubElement(scene_world, "geom", {"name": "floor", "type": "plane", "size": "0 0 0.05", "material": "ground_mat", "contype": "0", "conaffinity": "1", "friction": "1 0.02 0.002"})
    camera_distance = max(2.0, root_height * 3.5)
    ET.SubElement(
        scene_world,
        "camera",
        {
            "name": "overview",
            "pos": fmt((camera_distance, -camera_distance, max(1.0, root_height * 1.3))),
            "mode": "targetbody",
            "target": root_link,
        },
    )
    scene_path = output_dir / "scene.xml"
    write_xml(scene_path, scene)
    return robot_path, scene_path, joint_order, actuator_names


def usd_safe(name: str) -> str:
    return Tf.MakeValidIdentifier(name)


def add_usd_transform(xform: UsdGeom.Xform, origin: Origin) -> None:
    if any(abs(value) > 1e-14 for value in origin.xyz):
        xform.AddTranslateOp().Set(Gf.Vec3d(*origin.xyz))
    if any(abs(value) > 1e-14 for value in origin.rpy):
        qw, qx, qy, qz = rpy_to_quat(origin.rpy)
        xform.AddOrientOp().Set(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)))


def author_mesh(mesh: trimesh.Trimesh, usd_mesh: UsdGeom.Mesh) -> None:
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    usd_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    usd_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    usd_mesh.CreateExtentAttr([Gf.Vec3f(*mesh.bounds[0]), Gf.Vec3f(*mesh.bounds[1])])
    usd_mesh.CreateDoubleSidedAttr(True)


def add_usd_primitive(stage: Usd.Stage, geometry: ET.Element, path: str) -> Usd.Prim:
    box = geometry.find("box")
    if box is not None:
        size = parse_vector(box.get("size"), 3, (0.0, 0.0, 0.0))
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        return cube.GetPrim()
    sphere = geometry.find("sphere")
    if sphere is not None:
        value = UsdGeom.Sphere.Define(stage, path)
        value.CreateRadiusAttr(float(sphere.get("radius", "0")))
        return value.GetPrim()
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        value = UsdGeom.Cylinder.Define(stage, path)
        value.CreateRadiusAttr(float(cylinder.get("radius", "0")))
        value.CreateHeightAttr(float(cylinder.get("length", "0")))
        value.CreateAxisAttr(UsdGeom.Tokens.z)
        return value.GetPrim()
    raise ValueError("Unsupported USD primitive geometry")


def build_usd(
    spec: ModelSpec,
    urdf_path: Path,
    links: dict[str, ET.Element],
    joints: list[JointInfo],
    root_link: str,
    targets: dict[str, float],
    cache: dict[Path, trimesh.Trimesh],
    output_dir: Path,
) -> tuple[Path, Path, Path, dict[str, object]]:
    usdc_path = output_dir / f"{spec.slug}.usdc"
    usda_path = output_dir / f"{spec.slug}.usda"
    joint_map_path = output_dir / "joint_map.json"
    stage = Usd.Stage.CreateNew(str(usdc_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root_path = f"/{usd_safe(spec.slug)}"
    root_xform = UsdGeom.Xform.Define(stage, root_path)
    stage.SetDefaultPrim(root_xform.GetPrim())
    root_xform.GetPrim().CreateAttribute("robot:sourceFormat", Sdf.ValueTypeNames.String).Set("URDF")
    root_xform.GetPrim().CreateAttribute("robot:physicsAuthority", Sdf.ValueTypeNames.String).Set("MuJoCo")
    library_path = f"{root_path}/__MeshLibrary"
    library = UsdGeom.Xform.Define(stage, library_path)
    library.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    prototype_paths: dict[Path, str] = {}
    mesh_records: dict[str, object] = {}
    for node in geometry_mesh_nodes(links):
        filename = node.get("filename")
        if not filename:
            continue
        source = resolve_mesh(urdf_path, filename)
        if source in prototype_paths:
            continue
        digest = hashlib.sha1(str(source).encode("utf-8")).hexdigest()[:8]
        prototype_path = f"{library_path}/{usd_safe(safe_stem(source))}_{digest}"
        mesh = load_mesh(source, cache)
        author_mesh(mesh, UsdGeom.Mesh.Define(stage, prototype_path))
        prototype_paths[source] = prototype_path
        mesh_records[source.name + "_" + digest] = {
            "source": str(source),
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.faces)),
        }

    children_by_parent: dict[str, list[JointInfo]] = {}
    for joint in joints:
        children_by_parent.setdefault(joint.parent, []).append(joint)
    joint_records: list[dict[str, object]] = []
    link_paths: dict[str, str] = {}

    def add_link(link_name: str, parent_path: str, incoming: JointInfo | None) -> None:
        link_path = f"{parent_path}/{usd_safe(link_name)}"
        link_xform = UsdGeom.Xform.Define(stage, link_path)
        link_paths[link_name] = link_path
        prim = link_xform.GetPrim()
        prim.CreateAttribute("robot:linkName", Sdf.ValueTypeNames.String).Set(link_name)
        if incoming is not None:
            add_usd_transform(link_xform, incoming.origin)
            prim.CreateAttribute("robot:jointName", Sdf.ValueTypeNames.String).Set(incoming.name)
            prim.CreateAttribute("robot:jointType", Sdf.ValueTypeNames.String).Set(incoming.joint_type)
            prim.CreateAttribute("robot:jointAxis", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*incoming.axis))
            prim.CreateAttribute("robot:readyValue", Sdf.ValueTypeNames.Double).Set(targets.get(incoming.name, 0.0))
            joint_records.append(
                {
                    "joint": incoming.name,
                    "type": incoming.joint_type,
                    "parent_link": incoming.parent,
                    "child_link": incoming.child,
                    "usd_prim_path": link_path,
                    "axis": list(incoming.axis),
                    "lower": incoming.lower,
                    "upper": incoming.upper,
                    "effort": incoming.effort,
                    "ready_value": targets.get(incoming.name, 0.0),
                    "mujoco_actuator": ("vel_" if is_wheel_joint(incoming) else "pos_") + incoming.name if incoming.joint_type != "fixed" else None,
                }
            )
        link = links[link_name]
        for index, visual in enumerate(link.findall("visual")):
            geometry = visual.find("geometry")
            if geometry is None:
                continue
            visual_path = f"{link_path}/Visual_{index}"
            visual_xform = UsdGeom.Xform.Define(stage, visual_path)
            add_usd_transform(visual_xform, parse_origin(visual.find("origin")))
            mesh_node = geometry.find("mesh")
            if mesh_node is not None:
                filename = mesh_node.get("filename")
                if not filename:
                    continue
                source = resolve_mesh(urdf_path, filename)
                scale = mesh_scale(mesh_node)
                if scale != (1.0, 1.0, 1.0):
                    visual_xform.AddScaleOp().Set(Gf.Vec3f(*scale))
                geometry_prim = UsdGeom.Mesh.Define(stage, f"{visual_path}/Mesh").GetPrim()
                geometry_prim.GetReferences().AddInternalReference(prototype_paths[source])
            else:
                geometry_prim = add_usd_primitive(stage, geometry, f"{visual_path}/Geometry")
            rgba = material_rgba(visual)
            imageable = UsdGeom.Gprim(geometry_prim)
            imageable.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(*rgba[:3])])
            imageable.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([rgba[3]])
        for child_joint in children_by_parent.get(link_name, []):
            add_link(child_joint.child, link_path, child_joint)

    links_root = UsdGeom.Xform.Define(stage, f"{root_path}/Links")
    add_link(root_link, links_root.GetPath().pathString, None)
    stage.GetRootLayer().Save()
    stage.GetRootLayer().Export(str(usda_path))
    payload = {
        "project_id": spec.project_id,
        "robot": spec.display_name,
        "category": spec.category,
        "source_urdf": str(urdf_path),
        "usd_default_prim": root_path,
        "root_link": root_link,
        "units": {"length": "meter", "joint_angle": "radian"},
        "coordinate_system": "right-handed Z-up; UE converts to left-handed centimeters on import/runtime",
        "joints": joint_records,
    }
    joint_map_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return usdc_path, usda_path, joint_map_path, {"links": link_paths, "meshes": mesh_records}


def validate_mujoco(scene_path: Path, balance_assist: bool) -> dict[str, object]:
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key_id < 0:
        raise RuntimeError("Missing stand keyframe")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    initial_root = data.qpos[:3].copy()
    initial_contacts = int(data.ncon)
    steps = int(round(1.0 / model.opt.timestep))
    max_contacts = initial_contacts
    for _ in range(steps):
        mujoco.mj_step(model, data)
        max_contacts = max(max_contacts, int(data.ncon))
    final_root = data.qpos[:3].copy()
    finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    z_drop = float(initial_root[2] - final_root[2])
    physical_ok = bool(finite and final_root[2] > 0.05 and (balance_assist or z_drop < max(0.3, initial_root[2] * 0.7)))
    return {
        "compiled": True,
        "model": {
            "nbody": int(model.nbody),
            "njnt": int(model.njnt),
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "ngeom": int(model.ngeom),
            "nmesh": int(model.nmesh),
            "nsensor": int(model.nsensor),
            "neq": int(model.neq),
            "total_mass_kg": float(np.sum(model.body_mass)),
        },
        "joint_names": [model.joint(index).name for index in range(model.njnt)],
        "actuator_names": [model.actuator(index).name for index in range(model.nu)],
        "simulation": {
            "keyframe": "stand",
            "duration_s": 1.0,
            "steps": steps,
            "initial_root_pos_m": initial_root.tolist(),
            "final_root_pos_m": final_root.tolist(),
            "root_translation_m": float(np.linalg.norm(final_root - initial_root)),
            "root_z_drop_m": z_drop,
            "initial_contacts": initial_contacts,
            "max_contacts": max_contacts,
            "finite_state": finite,
            "physical_sanity_passed": physical_ok,
            "standing_balance_assist": balance_assist,
        },
    }


def validate_usd(path: Path) -> dict[str, object]:
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"Unable to reopen USD: {path}")
    prims = list(stage.Traverse())
    return {
        "opened": True,
        "default_prim": stage.GetDefaultPrim().GetPath().pathString,
        "up_axis": UsdGeom.GetStageUpAxis(stage),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "prim_count": len(prims),
        "link_prim_count": len([prim for prim in prims if prim.HasAttribute("robot:linkName")]),
        "joint_prim_count": len([prim for prim in prims if prim.HasAttribute("robot:jointName")]),
        "mesh_prim_count": len([prim for prim in prims if prim.IsA(UsdGeom.Mesh)]),
    }


CONTROL_SCRIPT = r'''#!/usr/bin/env python3
"""Generic joint-control dashboard for a generated Robot Lab project."""

from __future__ import annotations

import argparse
import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import mujoco
import mujoco.viewer
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=Path(__file__).with_name("scene.xml"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=2.0)
    return parser.parse_args()


class Controller:
    def __init__(self, scene: Path):
        self.model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
        self.data = mujoco.MjData(self.model)
        self.lock = threading.RLock()
        self.running = True
        self.paused = False
        self.reset()

    def reset(self):
        with self.lock:
            key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
            if key < 0:
                mujoco.mj_resetData(self.model, self.data)
            else:
                mujoco.mj_resetDataKeyframe(self.model, self.data, key)
            mujoco.mj_forward(self.model, self.data)

    def run_headless(self, duration: float):
        end = self.data.time + duration
        while self.data.time < end:
            mujoco.mj_step(self.model, self.data)
        print({"time": float(self.data.time), "root_pos": self.data.qpos[:3].tolist(), "finite": bool(np.all(np.isfinite(self.data.qpos)))})

    def viewer_loop(self):
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while self.running and viewer.is_running():
                start = time.perf_counter()
                with self.lock:
                    if not self.paused:
                        mujoco.mj_step(self.model, self.data)
                    viewer.sync()
                delay = self.model.opt.timestep - (time.perf_counter() - start)
                if delay > 0:
                    time.sleep(delay)
        self.running = False


class Dashboard:
    def __init__(self, controller: Controller):
        self.controller = controller
        self.root = tk.Tk()
        self.root.title("__DISPLAY_NAME__ - MuJoCo 关节控制")
        self.root.geometry("760x760+20+20")
        self.root.minsize(680, 620)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.selected = 0
        self._build()
        self.refresh()

    def _build(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="__DISPLAY_NAME__", font=("Microsoft YaHei UI", 17, "bold")).pack(side="left")
        ttk.Button(top, text="复位到 Ready 姿态 (R)", command=self.controller.reset).pack(side="right")
        self.telemetry = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.telemetry, padding=(10, 0, 10, 8), font=("Cascadia Mono", 10)).pack(fill="x")
        columns = ("id", "actuator", "joint", "mode", "actual", "target", "range")
        self.tree = ttk.Treeview(self.root, columns=columns, show="headings", height=20)
        labels = {"id": "#", "actuator": "执行器", "joint": "关节", "mode": "模式", "actual": "实际值", "target": "目标值", "range": "控制范围"}
        widths = {"id": 42, "actuator": 180, "joint": 175, "mode": 58, "actual": 78, "target": 78, "range": 125}
        for column in columns:
            self.tree.heading(column, text=labels[column])
            self.tree.column(column, width=widths[column], anchor="center" if column not in {"actuator", "joint"} else "w")
        scroll = ttk.Scrollbar(self.root, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="top", fill="both", expand=True, padx=(10, 28))
        scroll.place(relx=1.0, x=-24, y=92, relheight=0.66, anchor="ne")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        editor = ttk.LabelFrame(self.root, text="选中关节控制", padding=10)
        editor.pack(fill="x", padx=10, pady=10)
        self.selected_label = tk.StringVar(value="")
        ttk.Label(editor, textvariable=self.selected_label).pack(anchor="w")
        self.value = tk.DoubleVar(value=0.0)
        self.scale = tk.Scale(editor, orient="horizontal", resolution=0.01, variable=self.value, command=self.on_scale, length=680)
        self.scale.pack(fill="x")
        buttons = ttk.Frame(editor)
        buttons.pack(fill="x", pady=(5, 0))
        for text, delta in (("-0.5", -0.5), ("-0.1", -0.1), ("归零", math.nan), ("+0.1", 0.1), ("+0.5", 0.5)):
            ttk.Button(buttons, text=text, command=lambda d=delta: self.nudge(d)).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Label(self.root, text="提示：位置执行器单位为 rad，轮子速度执行器单位为 rad/s。人形项目的 standing_balance_assist 只用于稳定预览，不是行走控制器。", padding=(10, 0, 10, 10), wraplength=720).pack(fill="x")
        self.root.bind("r", lambda _event: self.controller.reset())

    def actuator_row(self, index):
        model, data = self.controller.model, self.controller.data
        joint_id = int(model.actuator_trnid[index, 0])
        qpos_id = int(model.jnt_qposadr[joint_id])
        actuator = model.actuator(index).name
        mode = "速度" if actuator.startswith("vel_") else "位置"
        actual = data.qvel[int(model.jnt_dofadr[joint_id])] if mode == "速度" else data.qpos[qpos_id]
        limited = bool(model.actuator_ctrllimited[index])
        low, high = model.actuator_ctrlrange[index] if limited else (-1.0, 1.0)
        return actuator, model.joint(joint_id).name, mode, float(actual), float(data.ctrl[index]), float(low), float(high)

    def on_select(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        self.selected = int(selection[0])
        with self.controller.lock:
            actuator, joint, mode, _actual, target, low, high = self.actuator_row(self.selected)
        self.selected_label.set(f"{self.selected}: {joint} / {actuator} / {mode}")
        self.scale.configure(from_=low, to=high, resolution=max(0.001, (high - low) / 1000.0))
        self.value.set(target)

    def on_scale(self, _value=None):
        with self.controller.lock:
            self.controller.data.ctrl[self.selected] = float(self.value.get())

    def nudge(self, delta):
        with self.controller.lock:
            low, high = self.controller.model.actuator_ctrlrange[self.selected]
            value = 0.0 if math.isnan(delta) else float(self.controller.data.ctrl[self.selected] + delta)
            value = float(np.clip(value, low, high))
            self.controller.data.ctrl[self.selected] = value
        self.value.set(value)

    def refresh(self):
        if not self.controller.running:
            self.close()
            return
        with self.controller.lock:
            data = self.controller.data
            root = data.qpos[:3]
            self.telemetry.set(f"t={data.time:7.2f}s | root=({root[0]:+.3f}, {root[1]:+.3f}, {root[2]:+.3f}) m | contacts={data.ncon} | actuators={self.controller.model.nu}")
            selected_items = self.tree.selection()
            for index in range(self.controller.model.nu):
                actuator, joint, mode, actual, target, low, high = self.actuator_row(index)
                values = (index, actuator, joint, mode, f"{actual:+.3f}", f"{target:+.3f}", f"[{low:+.2f}, {high:+.2f}]")
                item = str(index)
                if self.tree.exists(item):
                    self.tree.item(item, values=values)
                else:
                    self.tree.insert("", "end", iid=item, values=values)
            if not selected_items and self.controller.model.nu:
                self.tree.selection_set("0")
                self.on_select()
        self.root.after(100, self.refresh)

    def close(self):
        self.controller.running = False
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main():
    args = parse_args()
    controller = Controller(args.scene)
    if args.headless:
        controller.run_headless(args.duration)
        return 0
    thread = threading.Thread(target=controller.viewer_loop, daemon=True)
    thread.start()
    Dashboard(controller).root.mainloop()
    controller.running = False
    thread.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def write_project_docs(
    spec: ModelSpec,
    output: Path,
    urdf_path: Path,
    root_height: float,
    validation: dict[str, object],
) -> list[Path]:
    controller = output / "mujoco" / "control_robot.py"
    controller.write_text(CONTROL_SCRIPT.replace("__DISPLAY_NAME__", spec.display_name), encoding="utf-8")
    launcher = output / f"启动{spec.display_name.replace(' ', '')}控制器.bat"
    launcher.write_text(
        "@echo off\n"
        "chcp 65001 >nul\n"
        f'"{PYTHON_EXE}" "%~dp0mujoco\\control_robot.py"\n'
        "if errorlevel 1 pause\n",
        encoding="utf-8-sig",
    )
    balance_note = (
        "- 本项目启用了名为 `standing_balance_assist` 的根节点焊接约束，用于让人形/两足模型稳定预览；它不是动态平衡或行走控制器。\n"
        if spec.balance_assist
        else "- 本项目使用自由根节点，1 秒短时物理检查结果见 `validation.json`。\n"
    )
    readme = output / "README.md"
    readme.write_text(
        textwrap.dedent(
            f"""\
            # {spec.display_name}：MuJoCo + UE5 独立项目

            项目编号：`{spec.project_id}`  
            类型：`{spec.category}`  
            源 URDF：`{urdf_path}`

            ## 目录

            - `mujoco/{spec.slug}.xml`：从 URDF 转出的机器人本体 MJCF。
            - `mujoco/scene.xml`：地面、灯光、相机和机器人组成的入口场景。
            - `mujoco/assets/`：为 MuJoCo 统一三角化成 STL 的网格副本；源文件未修改。
            - `mujoco/control_robot.py`：通用关节控制面板，可读取实际值并修改目标值。
            - `ue5/{spec.slug}.usdc`：推荐在 UE5 USD Stage 中打开的二进制 USD。
            - `ue5/{spec.slug}.usda`：同一 USD 的文本版本，用于检查。
            - `ue5/joint_map.json`：URDF、MuJoCo 与 USD Link/Joint 映射。
            - `validation.json`：MuJoCo 编译、短时仿真和 USD 回读结果。
            - `manifest.json`：来源、参数、版本和文件哈希。

            ## 运行

            双击根目录的 `启动{spec.display_name.replace(' ', '')}控制器.bat`，或执行：

            ```powershell
            & '{PYTHON_EXE}' '{controller}'
            ```

            控制面板可以选择任意关节，查看实时位置/速度、目标值和控制范围，并用滑块修改目标。按 `R` 可恢复 Robot Lab 的 Ready 姿态。

            无窗口检查：

            ```powershell
            & '{PYTHON_EXE}' '{controller}' --headless --duration 2
            ```

            ## UE5 导入

            1. 在 UE5 启用 **USD Importer**。
            2. 打开 `Window > Virtual Production > USD Stage`。
            3. 打开 `{output / 'ue5' / (spec.slug + '.usdc')}`。
            4. 若需持久资产，执行 USD Stage 的 `Actions > Import`。

            USD 是按 URDF 父子关系组织的刚性 Link 层级，不是 UE Skeletal Mesh、Control Rig 或 Chaos Physics Asset。要让 UE 外观跟随 MuJoCo，应按 `joint_map.json` 把 MuJoCo 根位姿和关节值写到对应 USD/UE 组件。

            ## 验证边界

            {balance_note.rstrip()}
            - Ready 根高度来自 Robot Lab 配置：`{root_height:.4g} m`。
            - 关节位置/速度执行器是转换项目的通用预览控制，不代表厂商硬件控制器，也不等于已有训练好的行走策略。
            - 源 URDF 的质量、惯量、关节轴、限位和碰撞定义原则上得到保留；若源惯量张量本身不满足物理条件，会在 `validation.json` 中列名并由 MuJoCo `balanceinertia` 做最小兼容修正。复杂网格碰撞未自动简化。
            """
        ),
        encoding="utf-8",
    )
    source_notice = output / "SOURCE_AND_LICENSE.md"
    source_notice.write_text(
        f"# 来源与许可\n\n- 模型：{spec.display_name}\n- 源文件：`{urdf_path}`\n- Robot Lab 仓库根许可证：Apache-2.0。\n- 当前模型目录未发现单独许可证；重新分发或商用网格前仍应向原模型提供方确认。\n- 转换过程未修改源仓库。\n",
        encoding="utf-8",
    )
    return [controller, launcher, readme, source_notice]


def build_project(spec: ModelSpec) -> dict[str, object]:
    started = time.perf_counter()
    output = WORKSPACE / str(spec.project_id)
    output.mkdir(parents=True, exist_ok=True)
    mujoco_dir, ue5_dir = output / "mujoco", output / "ue5"
    mujoco_dir.mkdir(parents=True, exist_ok=True)
    ue5_dir.mkdir(parents=True, exist_ok=True)
    urdf_path = (ROBOTS_ROOT / spec.urdf_rel).resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(urdf_path)
    root_height, patterns = extract_robot_lab_pose(spec)
    links, joints, root_link = parse_robot(urdf_path)
    targets, pose_warnings = targets_from_patterns(joints, patterns)
    invalid_inertias = invalid_source_inertias(links)
    if invalid_inertias:
        pose_warnings.append(
            "Source inertia tensor required MuJoCo balanceinertia correction: " + ", ".join(invalid_inertias)
        )
    cache: dict[Path, trimesh.Trimesh] = {}
    mesh_outputs, mesh_records = prepare_mujoco_meshes(urdf_path, links, mujoco_dir / "assets", cache)
    robot_path, scene_path, joint_order, actuator_names = build_mjcf(
        spec,
        urdf_path,
        links,
        joints,
        root_link,
        root_height,
        targets,
        mesh_outputs,
        mujoco_dir,
    )
    usdc, usda, joint_map, usd_build = build_usd(spec, urdf_path, links, joints, root_link, targets, cache, ue5_dir)
    validation = {
        "project_id": spec.project_id,
        "robot": spec.display_name,
        "mujoco": validate_mujoco(scene_path, spec.balance_assist),
        "usd": validate_usd(usdc),
        "source_inertia": {
            "invalid_links": invalid_inertias,
            "mujoco_balanceinertia_enabled": True,
        },
        "warnings": pose_warnings,
    }
    validation_path = output / "validation.json"
    validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    doc_paths = write_project_docs(spec, output, urdf_path, root_height, validation)
    generated = [robot_path, scene_path, usdc, usda, joint_map, validation_path, *doc_paths, *(mujoco_dir / "assets").glob("*")]
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve()),
        "project": asdict(spec),
        "source": {
            "urdf": str(urdf_path),
            "urdf_sha256": sha256(urdf_path),
            "root_link": root_link,
            "root_height_m": root_height,
            "robot_lab_joint_pose_patterns": patterns,
            "license": "Robot Lab repository Apache-2.0; no model-local license found",
        },
        "conversion": {
            "joint_order": joint_order,
            "actuator_names": actuator_names,
            "balance_assist": spec.balance_assist,
            "mujoco_meshes": {str(path): record for path, record in mesh_records.items()},
            "usd_build": usd_build,
        },
        "versions": {
            "python": sys.version.split()[0],
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "trimesh": trimesh.__version__,
            "usd": Usd.GetVersion(),
        },
        "generated_hashes_sha256": {str(path.relative_to(output)): sha256(path) for path in generated if path.is_file()},
        "elapsed_s": time.perf_counter() - started,
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "BUILD_ERROR.txt").unlink(missing_ok=True)
    return {
        "project_id": spec.project_id,
        "slug": spec.slug,
        "display_name": spec.display_name,
        "category": spec.category,
        "status": "success",
        "output": str(output),
        "scene": str(scene_path),
        "ue5": str(usdc),
        "compiled": validation["mujoco"]["compiled"],
        "physical_sanity_passed": validation["mujoco"]["simulation"]["physical_sanity_passed"],
        "balance_assist": spec.balance_assist,
        "elapsed_s": time.perf_counter() - started,
    }


def write_global_index(results: list[dict[str, object]]) -> None:
    existing = {int(item["project_id"]): item for item in results}
    project_one_validation = WORKSPACE / "1" / "validation.json"
    rows: list[dict[str, object]] = []
    for spec in SPECS:
        if spec.project_id in existing:
            rows.append(existing[spec.project_id])
        elif spec.project_id == 1 and project_one_validation.is_file():
            rows.append(
                {
                    "project_id": 1,
                    "slug": spec.slug,
                    "display_name": spec.display_name,
                    "category": spec.category,
                    "status": "existing_verified_case_preserved",
                    "output": str(WORKSPACE / "1"),
                    "scene": str(WORKSPACE / "1" / "mujoco" / "scene.xml"),
                    "ue5": str(WORKSPACE / "1" / "ue5" / "agibot_d1.usdc"),
                }
            )
        elif (
            (WORKSPACE / str(spec.project_id) / "validation.json").is_file()
            and (WORKSPACE / str(spec.project_id) / "mujoco" / "scene.xml").is_file()
            and (WORKSPACE / str(spec.project_id) / "ue5" / f"{spec.slug}.usdc").is_file()
        ):
            validation = json.loads((WORKSPACE / str(spec.project_id) / "validation.json").read_text(encoding="utf-8"))
            rows.append(
                {
                    "project_id": spec.project_id,
                    "slug": spec.slug,
                    "display_name": spec.display_name,
                    "category": spec.category,
                    "status": "existing_generated_project",
                    "output": str(WORKSPACE / str(spec.project_id)),
                    "scene": str(WORKSPACE / str(spec.project_id) / "mujoco" / "scene.xml"),
                    "ue5": str(WORKSPACE / str(spec.project_id) / "ue5" / f"{spec.slug}.usdc"),
                    "compiled": bool(validation.get("mujoco", {}).get("compiled", False)),
                    "physical_sanity_passed": bool(validation.get("mujoco", {}).get("simulation", {}).get("physical_sanity_passed", False)),
                    "balance_assist": spec.balance_assist,
                }
            )
        else:
            rows.append(
                {
                    "project_id": spec.project_id,
                    "slug": spec.slug,
                    "display_name": spec.display_name,
                    "category": spec.category,
                    "status": "not_built_in_this_run",
                    "output": str(WORKSPACE / str(spec.project_id)),
                }
            )
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(ROBOTS_ROOT),
        "numbering_rule": "One numbered project per primary Robot Lab asset configuration; auxiliary lower-limb/hand variants are not duplicated.",
        "projects": rows,
    }
    (WORKSPACE / "robot_projects_index.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Robot Lab 编号项目总表",
        "",
        "一个编号对应一个主机器人型号；下半身版、锁腰版、带手版等辅助 URDF 不重复占号。",
        "",
        "| 编号 | 型号 | 类型 | 状态 | MuJoCo 入口 | UE5 USD |",
        "|---:|---|---|---|---|---|",
    ]
    for row in rows:
        project_id = int(row["project_id"])
        scene = f"`{row.get('scene', WORKSPACE / str(project_id) / 'mujoco' / 'scene.xml')}`"
        ue5 = f"`{row.get('ue5', WORKSPACE / str(project_id) / 'ue5' / (str(row['slug']) + '.usdc'))}`"
        lines.append(f"| {project_id} | {row['display_name']} | `{row['category']}` | `{row['status']}` | {scene} | {ue5} |")
    (WORKSPACE / "机器人项目总表.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.list:
        print(json.dumps([asdict(spec) for spec in SPECS], ensure_ascii=False, indent=2))
        return 0
    requested = set(args.project or range(1 if args.include_one else 2, 23))
    unknown = sorted(requested - {spec.project_id for spec in SPECS})
    if unknown:
        raise ValueError(f"Unknown project ids: {unknown}")
    results: list[dict[str, object]] = []
    for spec in SPECS:
        if spec.project_id not in requested:
            continue
        print(f"[{spec.project_id:02d}/22] BUILD {spec.display_name}", flush=True)
        try:
            result = build_project(spec)
        except Exception as exc:
            traceback.print_exc()
            result = {
                "project_id": spec.project_id,
                "slug": spec.slug,
                "display_name": spec.display_name,
                "category": spec.category,
                "status": "failed",
                "output": str(WORKSPACE / str(spec.project_id)),
                "error": f"{type(exc).__name__}: {exc}",
            }
            error_path = WORKSPACE / str(spec.project_id) / "BUILD_ERROR.txt"
            error_path.parent.mkdir(parents=True, exist_ok=True)
            error_path.write_text(traceback.format_exc(), encoding="utf-8")
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        write_global_index(results)
    failures = [result for result in results if result["status"] != "success"]
    print(json.dumps({"built": len(results) - len(failures), "failed": len(failures), "results": results}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
