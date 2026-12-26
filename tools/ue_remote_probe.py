"""Probe a running Unreal Editor instance through Python Remote Execution."""

import json
import sys
import time
from pathlib import Path


REMOTE_EXECUTION_DIR = Path(
    r"D:\虚拟引擎\UE_5.8\Engine\Plugins\Experimental\PythonScriptPlugin\Content\Python"
)
sys.path.insert(0, str(REMOTE_EXECUTION_DIR))

from remote_execution import MODE_EVAL_STATEMENT, RemoteExecution  # noqa: E402


def main() -> int:
    remote = RemoteExecution()
    try:
        remote.start()
        time.sleep(2.5)
        nodes = remote.remote_nodes
        print("NODES=" + json.dumps(nodes, ensure_ascii=False))
        if not nodes:
            print("ERROR=No Unreal Editor remote node found")
            return 2

        remote.open_command_connection(nodes[0]["node_id"])
        result = remote.run_command(
            "__import__('unreal').EditorLevelLibrary.get_editor_world().get_name()",
            exec_mode=MODE_EVAL_STATEMENT,
            raise_on_failure=True,
        )
        print("RESULT=" + json.dumps(result, ensure_ascii=False))
        return 0
    finally:
        remote.stop()


if __name__ == "__main__":
    raise SystemExit(main())
