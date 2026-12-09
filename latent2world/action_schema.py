# -*- coding: utf-8 -*-
"""Action space of the offline benchmarks.

  SYSTEM, parse_call   Qwen3-VL `mobile_use` tool-call schema and its parser
  render               action -> step text (clicks name the UI element under the point)
  step_ok              step-level match: action type + type-specific check
"""
import json
import re

SYSTEM = """You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name_for_human": "mobile_use", "name": "mobile_use", "description": "Use a touchscreen to interact with a mobile device, and take screenshots.\\n* The screen's resolution is {W}x{H}.\\n* Make sure to click any buttons, links, icons, etc. with the cursor tip in the center of the element.", "parameters": {"properties": {"action": {"description": "The action to perform.", "enum": ["key", "click", "long_press", "swipe", "type", "system_button", "open", "wait", "terminate"], "type": "string"}, "coordinate": {"description": "(x, y): The x, y pixel coordinate on the screen.", "type": "array"}, "coordinate2": {"description": "(x, y): swipe end point.", "type": "array"}, "text": {"description": "Text for the type/key/open actions.", "type": "string"}, "time": {"description": "seconds to wait", "type": "number"}, "button": {"description": "Back | Home | Menu | Enter", "enum": ["Back", "Home", "Menu", "Enter"], "type": "string"}, "status": {"description": "terminate status", "enum": ["success", "failure"], "type": "string"}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


def parse_call(txt, sx, sy):
    """Model output -> action dict. (sx, sy) scale the emitted coordinates to screen pixels."""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", txt, re.S)
    if not m:
        m = re.search(r"\{[^<>]*\"arguments\"[^<>]*\}", txt, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(1) if m.lastindex else m.group(0))
        a = d.get("arguments", d)
    except Exception:
        return None
    act = a.get("action")
    if act in ("click", "long_press"):
        c = a.get("coordinate") or [None, None]
        try:
            return {"action_type": "click" if act == "click" else "long_press",
                    "x": float(c[0]) * sx, "y": float(c[1]) * sy}
        except Exception:
            return None
    if act == "swipe":
        c1 = a.get("coordinate") or [0, 0]
        c2 = a.get("coordinate2") or c1
        try:
            dx, dy = float(c2[0]) - float(c1[0]), float(c2[1]) - float(c1[1])
        except Exception:
            return None
        return {"action_type": "scroll", "direction": swipe_dir(dy, dx)}
    if act == "type":
        return {"action_type": "input_text", "text": a.get("text", "")}
    if act == "open":
        return {"action_type": "open_app", "app_name": a.get("text", "")}
    if act == "system_button":
        b = str(a.get("button") or "").strip().lower()     # "back" / "BACK" are the same button
        if b == "back":
            return {"action_type": "navigate_back"}
        if b == "home":
            return {"action_type": "navigate_home"}
        if b in ("enter", "return"):
            return {"action_type": "press_enter"}
        return {"action_type": "wait"}
    if act == "wait":
        return {"action_type": "wait"}
    if act == "terminate":
        return {"action_type": "terminate"}
    if act == "key":
        # hosted API backbones emit "key" instead of system_button
        k = str(a.get("text") or a.get("button") or "").strip().lower().replace("keycode_", "")
        if k in ("enter", "return"):
            return {"action_type": "press_enter"}
        if k == "back":
            return {"action_type": "navigate_back"}
        if k == "home":
            return {"action_type": "navigate_home"}
        return None
    return None


def swipe_dir(dy, dx):
    """Finger travel -> content scroll direction (AndroidControl convention)."""
    if abs(dy) >= abs(dx):
        return "down" if dy < 0 else "up"
    return "right" if dx < 0 else "left"


def label_at(elements, x, y):
    """Smallest labelled element containing (x, y). `elements`: [[x1, y1, x2, y2, label, ...], ...]."""
    best, barea = None, float("inf")
    for e in elements or []:
        x1, y1, x2, y2, lab = e[0], e[1], e[2], e[3], e[4]
        if lab and x1 <= x <= x2 and y1 <= y <= y2:
            a = max(1, x2 - x1) * max(1, y2 - y1)
            if a < barea:
                barea, best = a, lab
    return best


def render(a, elements=None):
    """Action -> the natural-language phrasing used in histories and candidate lists."""
    if not a:
        return "invalid action"
    t = a.get("action_type")
    if t in ("click", "long_press"):
        verb = "Click" if t == "click" else "Long press"
        lab = label_at(elements, a.get("x", -1), a.get("y", -1)) if elements else None
        return f'{verb} "{lab}"' if lab else f'{verb} at point ({int(a.get("x", 0))}, {int(a.get("y", 0))})'
    if t == "scroll":
        return f'Scroll {a.get("direction", "down")}'
    if t == "input_text":
        return f'Type "{a.get("text", "")}"'
    if t == "open_app":
        return f'Open {a.get("app_name", "the app")}'
    if t == "answer":
        return f'Answer "{a.get("text", "")}"'
    return {"navigate_back": "Press the back button", "navigate_home": "Press the home button",
            "press_enter": "Press enter", "wait": "Wait for the screen to load",
            "terminate": "Mark the task as complete"}.get(t, str(t))


def step_ok(pred, row):
    """Is `pred` correct for eval row `row` (needs row['gt'], row['w'], row['h'], optional row['bbox'])?"""
    gt = row["gt"]
    if not pred or pred.get("action_type") != gt.get("action_type"):
        return False
    t = gt["action_type"]
    if t in ("click", "long_press"):
        try:
            x, y = float(pred.get("x", -1)), float(pred.get("y", -1))
        except Exception:
            return False
        bb = row.get("bbox")
        if bb:                                            # accessibility box when the dataset has one
            return bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3]
        return ((x - gt.get("x", 0)) ** 2 + (y - gt.get("y", 0)) ** 2) ** 0.5 <= 0.14 * min(row["w"], row["h"])
    if t == "scroll":
        return pred.get("direction") == gt.get("direction")
    if t in ("input_text", "answer"):
        a, b = str(pred.get("text", "")).strip().lower(), str(gt.get("text", "")).strip().lower()
        return a == b or (bool(a) and a in b) or (bool(b) and b in a)
    if t == "open_app":
        a, b = str(pred.get("app_name", "")).lower(), str(gt.get("app_name", "")).lower()
        return a == b or (bool(a) and a in b) or (bool(b) and b in a)
    return True
