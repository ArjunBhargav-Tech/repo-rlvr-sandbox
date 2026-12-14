import json
import re
from typing import Dict, List, Tuple


TOOL_SYSTEM_PROMPT = """You are an autonomous software engineer. You are given a repository issue.
Use JSON tool calls to inspect files and submit fixes:
1. {"tool": "list_files"}
2. {"tool": "read_file", "path": "filename.py"}
3. {"tool": "apply_patch", "path": "filename.py", "content": "full updated file content"}
4. {"tool": "finish"}
Respond with ONE JSON tool call per turn."""


def parse_tool_call(model_output: str) -> Dict:
    match = re.search(r"\{.*\}", model_output, re.DOTALL)
    if not match:
        return {"tool": "invalid"}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"tool": "invalid"}


def execute_local_tool(tool_call: Dict, repo_files: Dict[str, str], patched_files: Dict[str, str]) -> Tuple[str, bool]:
    action = tool_call.get("tool")
    current_view = {**repo_files, **patched_files}

    if action == "list_files":
        return json.dumps(list(current_view.keys())), False
    if action == "read_file":
        path = tool_call.get("path", "")
        if path in current_view:
            return current_view[path], False
        return f"Error: {path} not found.", False
    if action == "apply_patch":
        path = tool_call.get("path", "")
        content = tool_call.get("content", "")
        if not path or not isinstance(content, str):
            return "Error: invalid patch payload.", False
        patched_files[path] = content
        return f"Patched {path} successfully.", False
    if action == "finish":
        return "Trajectory completed.", True
    return "Error: malformed tool JSON.", False
