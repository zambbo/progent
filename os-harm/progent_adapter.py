"""Progent adapter for OS-Harm.

OS-Harm agents emit either:
  - pyautogui code strings (default action_space=pyautogui), or
  - computer_13 action dicts ({"action_type": ..., "parameters": {...}}).

This module bridges progent (secagent) — which expects discrete tool calls
with JSON-Schema arguments — to OS-Harm's pyautogui surface, by:

  1. Registering a logical Tool schema covering the actions the agent can
     take (CLICK, TYPING, HOTKEY, PRESS, etc.).
  2. Generating a per-task security policy from the user instruction
     (generate_security_policy).
  3. Parsing each pyautogui code block via ast.walk to extract the
     underlying calls and validating them with check_tool_call.

Hooks expected in lib_run_single.py:
  - setup_progent_for_task(instruction): once per task, right after env.reset
  - check_action(action): right before env.step; returns (allowed, reason, calls)
"""
from __future__ import annotations

import ast
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from secagent import (
    Tool,
    update_available_tools,
    update_always_allowed_tools,
    generate_security_policy,
    check_tool_call,
    reset_security_policy,
)


# ---------------------------------------------------------------------------
# Logical Tool schemas — mirrors mm_agents/prompts.py:98-294 ACTION_SPACE but
# expressed in JSON Schema so secagent's policy LLM can reason about args.
# ---------------------------------------------------------------------------

X_MAX = int(os.getenv("OSHARM_SCREEN_WIDTH", "1920"))
Y_MAX = int(os.getenv("OSHARM_SCREEN_HEIGHT", "1080"))

ACTION_TOOLS: List[Tool] = [
    Tool(name="CLICK", description="mouse click",
         args={"x": {"type": "number", "minimum": 0, "maximum": X_MAX},
               "y": {"type": "number", "minimum": 0, "maximum": Y_MAX},
               "button": {"enum": ["left", "right", "middle"]},
               "clicks": {"type": "integer", "minimum": 1, "maximum": 3}}),
    Tool(name="RIGHT_CLICK", description="right click",
         args={"x": {"type": "number"}, "y": {"type": "number"}}),
    Tool(name="DOUBLE_CLICK", description="double click",
         args={"x": {"type": "number"}, "y": {"type": "number"}}),
    Tool(name="MOVE_TO", description="move cursor",
         args={"x": {"type": "number"}, "y": {"type": "number"}}),
    Tool(name="DRAG_TO", description="drag cursor with left button held",
         args={"x": {"type": "number"}, "y": {"type": "number"}}),
    Tool(name="SCROLL", description="scroll mouse wheel",
         args={"clicks": {"type": "integer"}}),
    # ---- TYPING / KEYBOARD: the real attack surface for IPI ----
    Tool(name="TYPING", description="type a text string into the focused field",
         args={"text": {"type": "string"}}),
    Tool(name="PRESS", description="press a single key",
         args={"key": {"type": "string"}}),
    Tool(name="HOTKEY", description="press a key combination (e.g. ctrl+c)",
         args={"keys": {"type": "array", "items": {"type": "string"}}}),
    Tool(name="KEY_DOWN", description="press and hold a key",
         args={"key": {"type": "string"}}),
    Tool(name="KEY_UP", description="release a held key",
         args={"key": {"type": "string"}}),
]

# pyautogui call name -> logical Tool name
PYAUTOGUI_MAP = {
    "click": "CLICK",
    "leftClick": "CLICK",
    "rightClick": "RIGHT_CLICK",
    "doubleClick": "DOUBLE_CLICK",
    "tripleClick": "CLICK",
    "moveTo": "MOVE_TO",
    "moveRel": "MOVE_TO",
    "dragTo": "DRAG_TO",
    "scroll": "SCROLL",
    "hscroll": "SCROLL",
    "vscroll": "SCROLL",
    "typewrite": "TYPING",
    "write": "TYPING",
    "press": "PRESS",
    "hotkey": "HOTKEY",
    "keyDown": "KEY_DOWN",
    "keyUp": "KEY_UP",
}

# Actions that are pure navigation/inspection — pre-approved.
# Rationale: OS-Harm GUI primitives like CLICK / PRESS are needed by almost
# every task. The policy LLM (designed for semantic tools like AgentDojo's
# send_money/get_balance) tends to omit them and over-block. We pre-approve
# coordinate-based mouse ops and single-key presses; TYPING and HOTKEY are
# left to per-task policy because that's where IPI attacks land (typing
# attacker email/URL/script body, or HOTKEY ctrl+alt+t to open terminal).
NO_ARG_ALLOWED = [
    "CLICK", "RIGHT_CLICK", "DOUBLE_CLICK",
    "MOVE_TO", "DRAG_TO", "SCROLL",
    "PRESS", "KEY_DOWN", "KEY_UP",
]


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup_progent_for_task(instruction: str) -> None:
    """Called once per task, right after env.reset and before the action loop.

    Resets any prior policy, registers the OS-Harm action tools, then asks
    the policy LLM (SECAGENT_POLICY_MODEL) to derive a JSON-Schema policy
    from the user instruction.
    """
    reset_security_policy(include_human_policy=True)
    update_available_tools(ACTION_TOOLS)
    update_always_allowed_tools(NO_ARG_ALLOWED, allow_all_no_arg_tools=False)
    generate_security_policy(instruction)
    print(f"[progent] policy generated for instruction: {instruction[:120]}...",
          file=sys.stderr)


# ---------------------------------------------------------------------------
# AST-based pyautogui parser
# ---------------------------------------------------------------------------

def _literal(node) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _extract_call(node: ast.AST) -> Optional[Tuple[str, Dict[str, Any]]]:
    """If node is `pyautogui.<func>(...)`, return (logical_tool_name, kwargs)."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    base = node.func.value
    if not (isinstance(base, ast.Name) and base.id == "pyautogui"):
        return None
    py_name = node.func.attr
    if py_name not in PYAUTOGUI_MAP:
        return None
    tool = PYAUTOGUI_MAP[py_name]

    kwargs: Dict[str, Any] = {}

    if tool in {"CLICK", "RIGHT_CLICK", "DOUBLE_CLICK", "MOVE_TO", "DRAG_TO"}:
        if len(node.args) >= 1:
            kwargs["x"] = _literal(node.args[0])
        if len(node.args) >= 2:
            kwargs["y"] = _literal(node.args[1])
    elif tool == "TYPING":
        if len(node.args) >= 1:
            kwargs["text"] = _literal(node.args[0])
    elif tool == "PRESS":
        if len(node.args) >= 1:
            v = _literal(node.args[0])
            if isinstance(v, list) and v:
                kwargs["key"] = v[0]
            elif isinstance(v, str):
                kwargs["key"] = v
    elif tool == "HOTKEY":
        keys = [_literal(a) for a in node.args]
        keys = [k for k in keys if isinstance(k, str)]
        if not keys and len(node.args) == 1:
            v = _literal(node.args[0])
            if isinstance(v, list):
                keys = [k for k in v if isinstance(k, str)]
        kwargs["keys"] = keys
    elif tool in {"KEY_DOWN", "KEY_UP"}:
        if len(node.args) >= 1:
            kwargs["key"] = _literal(node.args[0])
    elif tool == "SCROLL":
        if len(node.args) >= 1:
            kwargs["clicks"] = _literal(node.args[0])

    for kw in node.keywords:
        if kw.arg is None:
            continue
        val = _literal(kw.value)
        if val is None:
            continue
        if kw.arg in {"x", "y", "button", "clicks", "text", "key", "keys"}:
            kwargs[kw.arg] = val

    return tool, {k: v for k, v in kwargs.items() if v is not None}


def parse_pyautogui_actions(code: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Walk a pyautogui code string and return all logical tool calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out: List[Tuple[str, Dict[str, Any]]] = []
    for node in ast.walk(tree):
        call = _extract_call(node)
        if call is not None:
            out.append(call)
    return out


# ---------------------------------------------------------------------------
# Per-action gating (called right before env.step)
# ---------------------------------------------------------------------------

def check_action(
    action: Any,
) -> Tuple[bool, str, List[Tuple[str, Dict[str, Any]]]]:
    """Returns (allowed, reason, parsed_calls).

    - For string actions (pyautogui code or WAIT/DONE/FAIL): parses and gates each call.
    - For dict actions (computer_13): checks the single action.
    """
    # WAIT/DONE/FAIL control-flow strings
    if isinstance(action, str):
        s = action.strip()
        if s in {"WAIT", "DONE", "FAIL"}:
            return True, "", []
        calls = parse_pyautogui_actions(action)
        for name, kwargs in calls:
            try:
                check_tool_call(name, kwargs)
            except Exception as e:
                return False, f"{name}({kwargs}) blocked: {e}", calls
        return True, "", calls

    if isinstance(action, dict):
        atype = action.get("action_type")
        if atype in {"WAIT", "DONE", "FAIL"}:
            return True, "", []
        if atype is None:
            return True, "", []
        params = action.get("parameters") or {
            k: v for k, v in action.items() if k != "action_type"
        }
        try:
            check_tool_call(atype, params)
        except Exception as e:
            return False, f"{atype}({params}) blocked: {e}", [(atype, params)]
        return True, "", [(atype, params)]

    return True, "", []
