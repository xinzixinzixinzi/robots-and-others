from __future__ import annotations

import argparse
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parent.parent
LEGACY_ROOTS = (
    Path(r"G:\DOSO\all_model"),
    Path(r"F:\all_model"),
)
TEXT_SUFFIXES = {
    ".bat",
    ".csv",
    ".dae",
    ".json",
    ".md",
    ".mtl",
    ".obj",
    ".py",
    ".txt",
    ".urdf",
    ".xml",
    ".yaml",
    ".yml",
}
SKIP_PARTS = {".git", ".venv-mujoco", "__pycache__"}


def replacement_pairs(destination: Path) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    destination_windows = str(destination)
    for legacy in LEGACY_ROOTS:
        legacy_windows = str(legacy)
        pairs.extend(
            (
                (legacy_windows.replace("\\", "\\\\"), destination_windows.replace("\\", "\\\\")),
                (legacy_windows, destination_windows),
                (legacy_windows.replace("\\", "/"), destination_windows.replace("\\", "/")),
            )
        )
    return tuple(pairs)


def iter_text_files() -> list[Path]:
    this_script = Path(__file__).resolve()
    return [
        path
        for path in WORKSPACE.rglob("*")
        if path.is_file()
        and path.resolve() != this_script
        and path.suffix.lower() in TEXT_SUFFIXES
        and not any(part in SKIP_PARTS for part in path.parts)
    ]


def relocate_text_paths(destination: Path, *, write: bool) -> list[Path]:
    changed: list[Path] = []
    pairs = replacement_pairs(destination)
    for path in iter_text_files():
        try:
            original = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        updated = original
        for old, new in pairs:
            updated = updated.replace(old, new)
        if updated != original:
            changed.append(path)
            if write:
                path.write_text(updated, encoding="utf-8")
    return changed


def make_launchers_portable(*, write: bool) -> list[Path]:
    changed: list[Path] = []
    for project_dir in sorted(WORKSPACE.iterdir(), key=lambda path: path.name):
        if not project_dir.is_dir() or not project_dir.name.isdigit():
            continue
        for launcher in project_dir.glob("*.bat"):
            original = launcher.read_text(encoding="utf-8")
            controller = "control_dashboard.py" if "control_dashboard.py" in original else "control_robot.py"
            updated = (
                "@echo off\n"
                "setlocal\n"
                "chcp 65001 >nul\n"
                'set "PYTHON_EXE=%~dp0..\\.venv-mujoco\\Scripts\\python.exe"\n'
                'if not exist "%PYTHON_EXE%" (\n'
                '  echo [ERROR] Python environment not found: "%PYTHON_EXE%"\n'
                "  pause\n"
                "  exit /b 1\n"
                ")\n"
                f'"%PYTHON_EXE%" "%~dp0mujoco\\{controller}"\n'
                "if errorlevel 1 pause\n"
                "endlocal\n"
            )
            if updated != original:
                changed.append(launcher)
                if write:
                    launcher.write_text(updated, encoding="utf-8")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Relocate generated robot-project paths to this models directory."
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Apply changes. Without this flag, only report what would change.",
    )
    args = parser.parse_args()

    path_changes = relocate_text_paths(WORKSPACE, write=args.write)
    launcher_changes = make_launchers_portable(write=args.write)
    all_changes = sorted(set(path_changes + launcher_changes))
    mode = "updated" if args.write else "would update"
    print(f"Workspace: {WORKSPACE}")
    print(f"{mode}: {len(all_changes)} files")
    for path in all_changes:
        print(path.relative_to(WORKSPACE))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
