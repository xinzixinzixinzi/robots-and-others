"""Unreal Editor script: report editor-time Go2 UDP bridge status."""

import json
import sys


python_dir = r"D:\mujoco\A820\Content\Python"
if python_dir not in sys.path:
    sys.path.insert(0, python_dir)

import go2_live_bridge


print("GO2_LIVE_STATUS=" + json.dumps(go2_live_bridge.status()))
