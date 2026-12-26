"""Run a Python script in the currently open Unreal Editor instance."""

import argparse
import json
import sys
import time
from pathlib import Path


REMOTE_EXECUTION_DIR = Path(
    r"D:\虚拟引擎\UE_5.8\Engine\Plugins\Experimental\PythonScriptPlugin\Content\Python"
)
sys.path.insert(0, str(REMOTE_EXECUTION_DIR))

from remote_execution import MODE_EXEC_FILE, RemoteExecution  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("script", type=Path)
    args = parser.parse_args()
    command = args.script.resolve().read_text(encoding="utf-8")

    remote = RemoteExecution()
    try:
        remote.start()
        time.sleep(2.0)
        nodes = [node for node in remote.remote_nodes if node.get("project_name") == "A"]
        if not nodes:
            print("No running Unreal Editor remote node found for project A", file=sys.stderr)
            return 2
        remote.open_command_connection(nodes[0]["node_id"])
        result = remote.run_command(
            command,
            unattended=True,
            exec_mode=MODE_EXEC_FILE,
            raise_on_failure=True,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        remote.stop()


if __name__ == "__main__":
    raise SystemExit(main())
