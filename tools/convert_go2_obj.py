"""Convert MuJoCo Go2 OBJ meshes to Unreal's centimeter, left-handed basis."""

from pathlib import Path


SOURCE_DIR = Path(r"D:\mujoco\models\unitree_go2\assets")
OUTPUT_DIR = Path(r"D:\mujoco\generated\go2_ue_obj")


def transform_xyz(parts: list[str], scale: float) -> str:
    x, y, z = (float(value) for value in parts[1:4])
    suffix = " " + " ".join(parts[4:]) if len(parts) > 4 else ""
    return f"{parts[0]} {scale * x:.8f} {-scale * y:.8f} {scale * z:.8f}{suffix}\n"


def convert_obj(source: Path, destination: Path) -> None:
    converted: list[str] = ["# Converted from MuJoCo coordinates to Unreal coordinates.\n"]
    for line in source.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True):
        parts = line.split()
        if not parts:
            converted.append(line)
        elif parts[0] == "v" and len(parts) >= 4:
            converted.append(transform_xyz(parts, 100.0))
        elif parts[0] == "vn" and len(parts) >= 4:
            converted.append(transform_xyz(parts, 1.0))
        elif parts[0] == "f" and len(parts) >= 4:
            converted.append("f " + " ".join(reversed(parts[1:])) + "\n")
        elif parts[0] not in {"mtllib", "usemtl"}:
            converted.append(line if line.endswith("\n") else line + "\n")
    destination.write_text("".join(converted), encoding="utf-8", newline="\n")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sources = sorted(SOURCE_DIR.glob("*.obj"))
    if len(sources) != 16:
        raise RuntimeError(f"Expected 16 Go2 OBJ files, found {len(sources)}")
    for source in sources:
        destination = OUTPUT_DIR / source.name
        convert_obj(source, destination)
        print(destination)


if __name__ == "__main__":
    main()
