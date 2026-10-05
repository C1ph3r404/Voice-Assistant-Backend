import os
import sys
import asyncio
import re
import ast
import json
import time
import uuid
import random
import subprocess
import threading
import shutil
import signal
import urllib.request
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, AsyncGenerator
from pydantic import BaseModel
import ollama

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

MODEL_NAME = os.environ.get("KION_MODEL", "Ki0n_v1:latest")
DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# Persistent, event-loop aware Ollama client proxy
class _OllamaClientProxy:
    def __init__(self, host: str):
        self._host = host
        self._clients: Dict[Any, ollama.AsyncClient] = {}

    def _get_client(self) -> ollama.AsyncClient:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return ollama.AsyncClient(host=self._host)
        if loop not in self._clients:
            self._clients[loop] = ollama.AsyncClient(host=self._host)
        return self._clients[loop]

    def __getattr__(self, name: str):
        return getattr(self._get_client(), name)

_ollama_client = _OllamaClientProxy(DEFAULT_OLLAMA_HOST)

# Metacognition & RepE imports (lazy-loaded if available)
try:
    from backend.llm.metacognition_engine import MetacognitionEngine, MetacognitionMetrics
    from backend.llm.epistemic_router import RepEEpistemicSteerer, EpistemicRouter
    METACOG_AVAILABLE = True
except ImportError:
    METACOG_AVAILABLE = False
    MetacognitionEngine = None
    MetacognitionMetrics = None
    RepEEpistemicSteerer = None
    EpistemicRouter = None

_metacog_router = None
_metacog_steerer = None
_metacog_initialized = False

def get_epistemic_router(local_model_path: Optional[Path] = None):
    """Lazy initializer for Metacognition Epistemic Router & RepE Steerer."""
    global _metacog_router, _metacog_steerer, _metacog_initialized
    if _metacog_initialized:
        return _metacog_router, _metacog_steerer
    _metacog_initialized = True
    if not METACOG_AVAILABLE:
        return None, None
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        model_path = local_model_path or (WORKSPACE_ROOT / "FineTuning" / "model")
        if not (model_path / "config.json").exists():
            return None, None
        torch.set_num_threads(8)
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )
        model.eval()
        engine = MetacognitionEngine(model=model, tokenizer=tokenizer)
        # Activation steering disabled: keep probing only without RepE steerer
        # _metacog_steerer = RepEEpistemicSteerer(model=model, tokenizer=tokenizer)
        _metacog_steerer = None
        _metacog_router = EpistemicRouter(engine=engine, steerer=None)
        print("🧠 [Metacognition Probing Engine initialized on backend (steering disabled)]")
    except Exception as e:
        print(f"Warning: Metacognition initialization skipped: {e}")
        _metacog_router = None
        _metacog_steerer = None
    return _metacog_router, _metacog_steerer


# =====================================================================
# Tiered Tool Architecture Specifications
# =====================================================================

BASELINE_HOT_TOOLS = [
    {
        "name": "load_tool",
        "description": "Loads the full parameter schema for a Tier 2 cold tool from the capability registry.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The exact name of the cold tool capability to load."
                }
            },
            "required": ["name"]
        }
    },
    {
        "name": "sys_exec",
        "description": "Executes shell commands on the local machine.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The exact shell command string to execute."
                }
            },
            "required": ["command"]
        }
    },
    {
        "name": "ask_antigravity",
        "description": "Utility integration for deep research and delegated coding tasks.",
        "parameters": {
            "type": "object",
            "properties": {
                "task_description": {
                    "type": "string",
                    "description": "Specification for task description"
                }
            },
            "required": ["task_description"]
        }
    }
]

BASELINE_COLD_REGISTRY = {
    "read_file": {
        "name": "read_file",
        "description": "Reads contents of a file on the local filesystem.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or relative file path."
                }
            },
            "required": ["path"]
        }
    },
    "write_file": {
        "name": "write_file",
        "description": "Writes text content to a destination file on disk.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Destination file path."
                },
                "content": {
                    "type": "string",
                    "description": "Text content to write."
                }
            },
            "required": ["path", "content"]
        }
    },
    "web_fetch": {
        "name": "web_fetch",
        "description": "Utility integration for fetching web pages or APIs.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Target URL endpoint"
                }
            },
            "required": ["url"]
        }
    }
}

# =====================================================================
# Mobile App Tool Definitions & Tier Classifications
# =====================================================================

APP_TOOL_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    # Hot tier client tools
    "open_app": {
        "name": "open_app",
        "description": "Searches installed applications and launches the app.",
        "parameters": {
            "type": "object",
            "properties": {
                "app_name": {
                    "type": "string",
                    "description": "Searches installed applications and launches the app."
                }
            },
            "required": ["app_name"]
        }
    },
    "set_alarm": {
        "name": "set_alarm",
        "description": "Sets an Android system alarm.",
        "parameters": {
            "type": "object",
            "properties": {
                "hour": {
                    "type": "integer",
                    "description": "Hour of the alarm (0-23)."
                },
                "minute": {
                    "type": "integer",
                    "description": "Minute of the alarm (0-59)."
                },
                "message": {
                    "type": "string",
                    "description": "Alarm label or message."
                }
            },
            "required": ["hour", "minute"]
        }
    },
    "make_phone_call": {
        "name": "make_phone_call",
        "description": "Calls a contact by name from contacts list or dials a phone number directly.",
        "parameters": {
            "type": "object",
            "properties": {
                "contact_name": {
                    "type": "string",
                    "description": "Contact name from contacts list."
                },
                "phone_number": {
                    "type": "string",
                    "description": "Phone number to dial directly."
                }
            }
        }
    },
    # Cold tier client tools
    "spotify_control": {
        "name": "spotify_control",
        "description": "Search & play songs, or control playback (pause, resume, next, previous).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "Playback action (e.g. play, pause, resume, next, previous)."
                },
                "query": {
                    "type": "string",
                    "description": "Search query for song, artist, album, or playlist."
                }
            },
            "required": ["action"]
        }
    },
    "capture_camera_image": {
        "name": "capture_camera_image",
        "description": "Takes a silent photo with the chosen camera and saves it to cache.",
        "parameters": {
            "type": "object",
            "properties": {
                "camera": {
                    "type": "string",
                    "enum": ["front", "back"],
                    "description": "Camera to capture photo from ('front' or 'back')."
                }
            },
            "required": ["camera"]
        }
    },
    "take_screenshot": {
        "name": "take_screenshot",
        "description": "Saves the active screen capture bitmap from the assistant session.",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    },
    "read_screen_text": {
        "name": "read_screen_text",
        "description": "Extracts all visible UI elements, text, and descriptions from the active screen.",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    },
    "toggle_flashlight": {
        "name": "toggle_flashlight",
        "description": "Turns the camera LED torch on or off.",
        "parameters": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "enum": ["on", "off"],
                    "description": "Flashlight power state ('on' or 'off')."
                }
            },
            "required": ["state"]
        }
    }
}

# Explicit hot tier tool names per architecture policy
HOT_TIER_APP_TOOLS = {"open_app", "set_alarm", "make_phone_call"}

DEFAULT_APP_HOT_TOOLS = [
    APP_TOOL_DEFINITIONS["open_app"],
    APP_TOOL_DEFINITIONS["set_alarm"],
    APP_TOOL_DEFINITIONS["make_phone_call"]
]

DEFAULT_APP_COLD_REGISTRY = {
    k: APP_TOOL_DEFINITIONS[k]
    for k in (
        "spotify_control",
        "capture_camera_image",
        "take_screenshot",
        "read_screen_text",
        "toggle_flashlight"
    )
}


def build_system_prompt(hot_tools: List[Dict[str, Any]], cold_tools: Dict[str, Dict[str, Any]]) -> str:
    """Builds the canonical Ki0n system prompt matching the fine-tuning dataset schema."""
    hot_tools_json = json.dumps(hot_tools, indent=2)
    cold_tools_lines = [f"- {name}: {meta.get('description', '')}" for name, meta in cold_tools.items()]
    cold_tools_str = "\n".join(cold_tools_lines)

    return f"""You are Kion. You are an expressive, sharp, witty, and deeply competent digital companion.

# Expressive Turn Modulation & Voice Guidelines
- Express emotion naturally when appropriate using inline tags (e.g., `[playful=0.6]`, `[calm=0.5]`, `[curious=0.7]`). Default to neutral/untagged when objective.
- Respond concisely, authentically, and without corporate filler.

# Tool Calling & Tiered Tool Architecture
You operate in a Tiered Tool Architecture to preserve real-time sub-second voice latency:

## 1. Tier 1: Hot Tools (Full Schema Available)
You have direct execution access to Tier 1 Hot Tools below. Invoke them directly when needed:
```json
{hot_tools_json}
```

## 2. Tier 2: Cold Capabilities (Metadata Only)
For capabilities listed below, only metadata is available in your prompt. When the user requests a cold tool, you MUST first call `load_tool(name="<tool_name>")` to fetch its full parameter schema. The orchestrator will inject the schema in a `tool` response, and you will immediately call the concrete function.

Available Cold Capabilities:
{cold_tools_str}

## 3. Tool Call Syntax
Always invoke tools using the canonical format:
<tool_call>
function_name(arg_name="value")
</tool_call>
"""


# =====================================================================
# Tool Call Parsing & Invocation Extraction
# =====================================================================

class ParsedToolCall(BaseModel):
    name: str
    args: Dict[str, Any]
    raw_block: str = ""
    id: str = ""
    error: Optional[str] = None


def _parse_invocation(invocation: str) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """Extracts function name, argument dictionary, and validation error (if malformed) from invocation string."""
    clean = invocation.strip()
    if not clean:
        return None, {}, "Error: Tool call syntax is invalid: <tool_call> block is empty."

    # Check for missing parentheses (e.g. set_alarm hour=7)
    if "(" not in clean:
        first_token = clean.split()[0] if clean.split() else "function"
        return first_token, {}, f"Error: Tool call syntax is invalid: '{clean}'. Missing parentheses around arguments. Expected: {first_token}(param=value), e.g. {first_token}(hour=7, minute=0)."

    # Check for missing closing parenthesis
    if not clean.endswith(")"):
        func_token = clean.split("(")[0].strip() if "(" in clean else "function"
        return func_token, {}, f"Error: Tool call syntax is invalid: '{clean}'. Missing closing parenthesis: expected {func_token}(param=value)."

    # Attempt 1: AST evaluation
    try:
        tree = ast.parse(clean)
        call_node = tree.body[0].value
        if isinstance(call_node, ast.Call):
            func_name = call_node.func.id if isinstance(call_node.func, ast.Name) else None
            kwargs = {}
            for kw in call_node.keywords:
                try:
                    kwargs[kw.arg] = ast.literal_eval(kw.value)
                except Exception:
                    kwargs[kw.arg] = getattr(kw.value, 'id', None) or getattr(kw.value, 'value', str(kw.value))
            for i, arg in enumerate(call_node.args):
                try:
                    kwargs[f"arg_{i}"] = ast.literal_eval(arg)
                except Exception:
                    kwargs[f"arg_{i}"] = str(arg)
            if func_name:
                return func_name, kwargs, None
    except Exception:
        pass

    # Regex extraction fallback
    match = re.match(r"^([a-zA-Z0-9_]+)\s*\((.*)\)\s*$", clean, re.DOTALL)
    if not match:
        func_token = clean.split("(")[0].strip() if "(" in clean else "function"
        return func_token, {}, f"Error: Tool call syntax is invalid: '{clean}'. Expected standard format: {func_token}(param=value)."

    func_name = match.group(1)
    args_raw = match.group(2).strip()
    kwargs = {}
    arg_pattern = r'([a-zA-Z0-9_]+)\s*=\s*(?:"""(.*?)"""|\'\'\'(.*?)\'\'\'|"([^"\\]*(?:\\.[^"\\]*)*)"|\'([^\'\\]*(?:\\.[^\'\\]*)*)\'|([^\s,]+)|(.*))'
    for m in re.finditer(arg_pattern, args_raw, re.DOTALL):
        k = m.group(1)
        val = m.group(2) or m.group(3) or m.group(4) or m.group(5) or m.group(6) or m.group(7)
        if val is not None:
            val_clean = val.strip().strip("'\"")
            if val_clean.lower() == "true":
                kwargs[k] = True
            elif val_clean.lower() == "false":
                kwargs[k] = False
            elif val_clean.isdigit():
                kwargs[k] = int(val_clean)
            else:
                kwargs[k] = val_clean
            if m.group(7) is not None and len(kwargs) > 0:
                break
    
    # If no kwargs extracted but there is raw text inside parentheses
    if not kwargs and args_raw:
        clean_val = args_raw.strip().strip("'\"")
        kwargs["command" if "exec" in func_name else "arg"] = clean_val

    return func_name, kwargs, None


def parse_tool_calls(text: str) -> Tuple[str, List[ParsedToolCall]]:
    """
    Parses <tool_call>...</tool_call> tags from generated text.
    Returns (pre_tool_ack_text, list_of_parsed_tool_calls).
    """
    tool_calls = []
    pattern = r"<\/?tool_call>\s*(.*?)\s*<\/tool_call>"
    matches = list(re.finditer(pattern, text, re.DOTALL))

    if matches:
        first_match = matches[0]
        pre_tool_ack = text[:first_match.start()].strip()
        for m in matches:
            content = m.group(1).strip()
            call_id = f"call_{uuid.uuid4().hex[:10]}"
            parsed_name, parsed_args, err = _parse_invocation(content)
            tool_calls.append(ParsedToolCall(
                name=parsed_name or "tool_call",
                args=parsed_args,
                raw_block=m.group(0),
                id=call_id,
                error=err
            ))
        return pre_tool_ack, tool_calls

    # Check unclosed <tool_call>
    unclosed_match = re.search(r"<tool_call>\s*(.*)", text, re.DOTALL)
    if unclosed_match:
        content = unclosed_match.group(1).strip()
        call_id = f"call_{uuid.uuid4().hex[:10]}"
        parsed_name, parsed_args, err = _parse_invocation(content)
        err_msg = err or f"Error: Tool call syntax is invalid: '{content}'. Missing closing </tool_call> tag."
        tool_calls.append(ParsedToolCall(
            name=parsed_name or "tool_call",
            args=parsed_args,
            raw_block=unclosed_match.group(0),
            id=call_id,
            error=err_msg
        ))
        pre_tool_ack = text[:unclosed_match.start()].strip()
        return pre_tool_ack, tool_calls

    # Check if raw text starts directly with function_name(...)
    clean_text = text.strip()
    if "(" in clean_text and clean_text.endswith(")"):
        parsed_name, parsed_args, err = _parse_invocation(clean_text)
        if parsed_name and not err:
            call_id = f"call_{uuid.uuid4().hex[:10]}"
            return "", [ParsedToolCall(name=parsed_name, args=parsed_args, raw_block=clean_text, id=call_id, error=None)]

    return text.strip(), []


# =====================================================================
# Server Tool Execution & Background Tasks
# =====================================================================

BG_TASKS: Dict[str, Dict[str, Any]] = {}

def _execute_antigravity_task(task_desc: str, task_info: Optional[Dict[str, Any]] = None) -> str:
    """Executes Antigravity delegated research agent via local CLI or sandbox."""
    user_agy = Path("/home/nate/.local/bin/agy")
    which_agy = shutil.which("agy")
    agy_bin = user_agy if user_agy.exists() else (Path(which_agy) if which_agy else None)
    if agy_bin and agy_bin.exists():
        try:
            proc = subprocess.Popen(
                [str(agy_bin), "-p", task_desc, "--dangerously-skip-permissions"],
                cwd=str(WORKSPACE_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                preexec_fn=os.setsid
            )
            if task_info is not None:
                task_info["process"] = proc
            stdout, _ = proc.communicate()
            if task_info and task_info.get("status") == "cancelled":
                return "Task killed by user"
            out = stdout.strip()
            if out:
                return out
        except Exception as e:
            if task_info and task_info.get("status") == "cancelled":
                return "Task killed by user"
            return f"Error executing Antigravity CLI: {e}"

    # Sandbox fallback if available
    try:
        from backend.tools.sandbox import SANDBOX_AVAILABLE
        ki0n_agy = Path("/home/Ki0n/.local/bin/agy")
        ki0n_dir = Path("/home/Ki0n/Ki0n_Helper")
        escaped_desc = task_desc.replace("'", "'\\''")
        if SANDBOX_AVAILABLE and ki0n_agy.exists():
            cd_prefix = f"cd '{ki0n_dir}' && " if ki0n_dir.exists() else ""
            cmd = f"{cd_prefix}/home/Ki0n/.local/bin/agy -p '{escaped_desc}' --dangerously-skip-permissions"
            full_command = ["sudo", "-n", "-u", "Ki0n", "-H", "--", "bash", "-c", cmd]
            proc = subprocess.Popen(
                full_command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                preexec_fn=os.setsid
            )
            if task_info is not None:
                task_info["process"] = proc
            stdout, _ = proc.communicate()
            if task_info and task_info.get("status") == "cancelled":
                return "Task killed by user"
            clean_out = stdout.strip()
            if clean_out and not clean_out.startswith("Error:"):
                return clean_out
    except Exception:
        pass

    return "Antigravity returned no output or CLI is unavailable."

def dispatch_antigravity_task(task_desc: str, task_id: Optional[str] = None) -> Tuple[str, threading.Thread]:
    """Dispatches an Antigravity task in a background worker thread."""
    if not task_id:
        task_id = f"ask_antigravity_{uuid.uuid4().hex[:8]}"

    task_info = {
        "task_id": task_id,
        "name": "ask_antigravity",
        "command": task_desc,
        "status": "running",
        "start_time": time.time(),
        "duration": None,
        "result": None,
        "process": None
    }
    BG_TASKS[task_id] = task_info

    def _worker():
        t_start = time.time()
        try:
            try:
                res = _execute_antigravity_task(task_desc, task_info=task_info)
            except TypeError:
                res = _execute_antigravity_task(task_desc)
        except Exception as e:
            res = f"Error: {e}"
        t_elapsed = round(time.time() - t_start, 2)
        task_info["duration"] = t_elapsed
        if task_info.get("status") == "cancelled":
            return
        if res and not str(res).startswith("Error:"):
            task_info["status"] = "completed"
            task_info["result"] = res
        else:
            task_info["status"] = "failed"
            task_info["result"] = res

    t = threading.Thread(target=_worker, daemon=True)
    task_info["thread"] = t
    t.start()
    return task_id, t

def _execute_sys_exec_task(cmd: str, task_info: Optional[Dict[str, Any]] = None) -> str:
    """Executes a system shell command via sandbox (restricted Ki0n user) or host fallback."""
    # Attempt 1: Sandbox via sudo -u Ki0n
    try:
        full_command = ["sudo", "-n", "-u", "Ki0n", "-H", "--", "bash", "-c", cmd]
        proc = subprocess.Popen(
            full_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid
        )
        if task_info is not None:
            task_info["process"] = proc
        stdout, _ = proc.communicate()
        if task_info and task_info.get("status") == "cancelled":
            return "Task killed by user"
        out = (stdout or "").strip()
        # If password required or user error, fail over to host execution
        if "sudo: a password is required" in out or "sudo: unknown user" in out:
            raise RuntimeError(out)
        return out or "[Command finished with no output]"
    except Exception:
        pass

    # Attempt 2: Direct host subprocess execution
    try:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid
        )
        if task_info is not None:
            task_info["process"] = proc
        stdout, _ = proc.communicate()
        if task_info and task_info.get("status") == "cancelled":
            return "Task killed by user"
        out = (stdout or "").strip()
        return out or "[Command finished with no output]"
    except Exception as e:
        if task_info and task_info.get("status") == "cancelled":
            return "Task killed by user"
        return f"Execution error: {e}"

def dispatch_sys_exec_task(cmd: str, task_id: Optional[str] = None) -> Tuple[str, threading.Thread]:
    """Dispatches a sys_exec task in a background worker thread."""
    if not task_id:
        task_id = f"sys_exec_{uuid.uuid4().hex[:8]}"

    task_info = {
        "task_id": task_id,
        "name": "sys_exec",
        "command": cmd,
        "status": "running",
        "start_time": time.time(),
        "duration": None,
        "result": None,
        "process": None
    }
    BG_TASKS[task_id] = task_info

    def _worker():
        t_start = time.time()
        try:
            res = _execute_sys_exec_task(cmd, task_info=task_info)
        except Exception as e:
            res = f"Execution error: {e}"
        t_elapsed = round(time.time() - t_start, 2)
        task_info["duration"] = t_elapsed
        if task_info.get("status") == "cancelled":
            return
        if res and not str(res).startswith("Execution error:") and not str(res).startswith("Error:"):
            task_info["status"] = "completed"
            task_info["result"] = res
        else:
            task_info["status"] = "failed"
            task_info["result"] = res

    t = threading.Thread(target=_worker, daemon=True)
    task_info["thread"] = t
    t.start()
    return task_id, t

def get_background_task(task_id: str) -> Optional[Dict[str, Any]]:
    return BG_TASKS.get(task_id)

def get_all_background_tasks() -> List[Dict[str, Any]]:
    return [
        {
            "id": t["task_id"],
            "name": t["name"],
            "command": t["command"],
            "status": t["status"],
            "duration": t.get("duration"),
            "result": t.get("result")
        }
        for t in BG_TASKS.values()
    ]

def cancel_background_task(task_id: str) -> bool:
    if task_id in BG_TASKS:
        task_info = BG_TASKS[task_id]
        task_info["status"] = "cancelled"
        task_info["result"] = "Task killed by user"
        proc = task_info.get("process")
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception as e:
                try:
                    proc.terminate()
                except Exception:
                    pass
        return True
    return False

def execute_server_tool(name: str, args: Dict[str, Any], cold_tools: Dict[str, Any]) -> Tuple[str, bool]:
    """Executes server-side tools (load_tool, sys_exec, read_file, web_fetch, ask_antigravity)."""
    if name == "ask_antigravity":
        task_desc = args.get("task_description", "")
        if not task_desc:
            return "Error: Missing 'task_description' argument.", False
        out = _execute_antigravity_task(task_desc)
        return out, True

    elif name == "load_tool":
        target = args.get("name", "")
        if target in cold_tools:
            meta = cold_tools[target]
            props = meta.get("parameters", {}).get("properties", {})
            req = meta.get("parameters", {}).get("required", [])
            lines = [f"Tool '{target}' loaded.", "Schema:"]
            if props:
                for p_name, p_info in props.items():
                    if isinstance(p_info, dict):
                        p_type = p_info.get("type", "any")
                        p_desc = p_info.get("description", "")
                    else:
                        p_type = str(p_info)
                        p_desc = ""
                    r_mark = "required" if p_name in req else "optional"
                    desc_str = f": {p_desc}" if p_desc else ""
                    lines.append(f"- {p_name} ({p_type}, {r_mark}){desc_str}")
            else:
                lines.append("- (No parameters required)")
            lines.append("Call this function now.")
            return "\n".join(lines), True
        return f"Error: Tool '{target}' not found in capability registry.", False

    elif name == "sys_exec":
        cmd = args.get("command", "") or args.get("cmd", "")
        if not cmd:
            return "Error: Empty command.", False
        out = _execute_sys_exec_task(cmd)
        if out.startswith("Execution error:"):
            return out, False
        return out, True

    elif name in ("get_task_status", "check_task_status", "get_async_status", "get_async_task_status"):
        task_id = args.get("task_id", "")
        task = get_background_task(task_id)
        if task:
            status = task["status"]
            if status == "running":
                elapsed = time.time() - task["start_time"]
                return json.dumps({
                    "task_id": task_id,
                    "status": "running",
                    "elapsed_seconds": round(elapsed, 1),
                    "command": task["command"]
                }), True
            else:
                return json.dumps({
                    "task_id": task_id,
                    "status": status,
                    "duration": task.get("duration"),
                    "result": task.get("result")
                }), True
        return json.dumps({"task_id": task_id, "status": "not_found", "error": "Unknown task_id"}), False

    elif name in ("cancel_task", "cancel_async_task"):
        task_id = args.get("task_id", "")
        cancelled = cancel_background_task(task_id)
        if cancelled:
            return json.dumps({"task_id": task_id, "status": "cancelled", "result": "Task killed by user"}), True
        return json.dumps({"task_id": task_id, "status": "not_found"}), False

    elif name == "read_file":
        path_str = args.get("path", "")
        if not path_str:
            return "Error: Missing path.", False
        try:
            with open(path_str, "r", encoding="utf-8", errors="replace") as f:
                return f.read(), True
        except Exception as e:
            return f"Error reading file: {e}", False

    elif name == "write_file":
        path_str = args.get("path", "")
        content = args.get("content", "")
        if not path_str:
            return "Error: Missing path.", False
        try:
            p = Path(path_str)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Successfully wrote {len(content)} bytes to {path_str}", True
        except Exception as e:
            return f"Error writing file: {e}", False

    elif name == "web_fetch":
        url = args.get("url", "")
        if not url:
            return "Error: Missing url.", False
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.read(10000).decode("utf-8", errors="replace"), True
        except Exception as e:
            return f"Error fetching web URL: {e}", False

    return f"Error: Tool '{name}' is not recognized on server.", False


# =====================================================================
# Response Structures
# =====================================================================

class RouterResponse(BaseModel):
    text: str
    audio_url: Optional[str] = None
    action: str = "CONVERSATION"  # "CONVERSATION" or "TOOL_CALL"
    command: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    id: Optional[str] = None
    metacognition: Optional[Dict[str, Any]] = None
    background_task: Optional[Dict[str, Any]] = None
    tool_list: Optional[Dict[str, List[str]]] = None


# =====================================================================
# Context Preparation & Dynamic Tool Setup
# =====================================================================

def unpack_details_message(content: str) -> List[Dict[str, str]]:
    """
    Unpacks an assistant message containing <details> blocks for tool calls and results
    into canonical fine-tuned sequence:
    1. assistant: <tool_call>func(...) </tool_call>
    2. tool: output
    3. assistant: final text
    """
    if "<details>" not in content:
        return [{"role": "assistant", "content": content}]

    pattern = r"<details>\s*<summary>(?:[^\w\s]*\s*)?(Tool Call|Tool Result|Background Task|Tool Unavailable):\s*([^<]+)</summary>(.*?)</details>"
    matches = list(re.finditer(pattern, content, re.DOTALL))
    if not matches:
        return [{"role": "assistant", "content": content}]

    unpacked = []
    last_end = 0
    current_tool = ""

    for m in matches:
        prefix = content[last_end:m.start()].strip()
        if prefix:
            unpacked.append({"role": "assistant", "content": prefix})

        card_type = m.group(1).strip()
        tool_name = m.group(2).strip()
        raw_body = m.group(3).strip()

        # Strip optional markdown code fences ```...```
        body = raw_body
        if body.startswith("```"):
            lines = body.splitlines()
            if len(lines) >= 2 and lines[-1].strip() == "```":
                body = "\n".join(lines[1:-1]).strip()

        if card_type == "Tool Call":
            current_tool = tool_name
            if re.match(r"^[a-zA-Z0-9_]+\s*\(", body):
                invocation = body
            elif "=" in body:
                args = []
                for line in body.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("'\"")
                        args.append(f'{k}="{v}"')
                invocation = f"{tool_name}({', '.join(args)})"
            elif body and body != "No parameters":
                invocation = f'{tool_name}(command="{body}")' if "exec" in tool_name else f'{tool_name}("{body}")'
            else:
                invocation = f"{tool_name}()"

            unpacked.append({
                "role": "assistant",
                "content": f"<tool_call>\n{invocation}\n</tool_call>"
            })
        elif card_type in ("Tool Result", "Background Task", "Tool Unavailable"):
            unpacked.append({
                "role": "tool",
                "name": tool_name or current_tool or "tool",
                "content": body
            })
        last_end = m.end()

    suffix = content[last_end:].strip()
    if suffix:
        unpacked.append({"role": "assistant", "content": suffix})

    return unpacked


def normalize_chat_history(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Normalizes multi-turn chat history into canonical fine-tuned sequence.
    Unpacks <details> blocks and OpenAI tool_calls into separate assistant <tool_call> and tool responses.
    """
    normalized = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")

        if role == "assistant":
            # Check OpenAI tool_calls structure
            if m.get("tool_calls"):
                tc_blocks = []
                for tc in m["tool_calls"]:
                    func = tc.get("function", {})
                    f_name = func.get("name", "")
                    args = func.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    args_str = ", ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}" for k, v in args.items())
                    tc_blocks.append(f"<tool_call>\n{f_name}({args_str})\n</tool_call>")
                full_content = (content + "\n" + "\n".join(tc_blocks)).strip()
                normalized.append({"role": "assistant", "content": full_content})
                continue

            # Check if details cards are embedded
            if "<details>" in content:
                unpacked = unpack_details_message(content)
                normalized.extend(unpacked)
                continue

            normalized.append(m)
        else:
            normalized.append(m)

    return normalized


def prepare_llm_messages(
    messages: List[Dict[str, Any]],
    app_tools: Optional[List[Dict[str, Any]]] = None
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Combines hot baseline tools with any client tools and prepends canonical system prompt.

    Tier Policy for Client Tools:
    - Hot tier (Tier 1): open_app, set_alarm, make_phone_call (along with baseline hot tools)
    - Cold tier (Tier 2): spotify_control, capture_camera_image, take_screenshot, read_screen_text,
                          toggle_flashlight (and any other client tools)
    """
    hot_tools = [dict(t) for t in BASELINE_HOT_TOOLS] + [dict(t) for t in DEFAULT_APP_HOT_TOOLS]
    cold_tools = {k: dict(v) for k, v in BASELINE_COLD_REGISTRY.items()}
    cold_tools.update({k: dict(v) for k, v in DEFAULT_APP_COLD_REGISTRY.items()})

    # Merge client tools into designated hot vs cold tiers
    if app_tools:
        for t in app_tools:
            name = t.get("name") or t.get("function", {}).get("name")
            if not name:
                continue
            desc = t.get("description") or t.get("function", {}).get("description", "")
            params = t.get("parameters") or t.get("function", {}).get("parameters", {"type": "object", "properties": {}})
            if isinstance(params, dict) and "type" not in params and "properties" not in params:
                params = {"type": "object", "properties": params}

            tool_entry = {
                "name": name,
                "description": desc,
                "parameters": params
            }

            if name in HOT_TIER_APP_TOOLS:
                idx = next((i for i, h in enumerate(hot_tools) if h.get("name") == name), None)
                if idx is not None:
                    hot_tools[idx] = tool_entry
                else:
                    hot_tools.append(tool_entry)
                cold_tools.pop(name, None)
            else:
                cold_tools[name] = tool_entry
                hot_tools = [h for h in hot_tools if h.get("name") != name]

    sys_prompt = build_system_prompt(hot_tools, cold_tools)

    normalized_messages = normalize_chat_history(messages)

    cleaned = []
    # Check if a custom system prompt exists in messages
    has_sys = any(m.get("role") == "system" for m in normalized_messages)
    if not has_sys:
        cleaned.append({"role": "system", "content": sys_prompt})

    for m in normalized_messages:
        role = m.get("role")
        if role == "system" and not has_sys:
            continue
        content = m.get("content", "")
        if role == "system" and has_sys:
            # Combine system prompt
            combined_sys = f"{sys_prompt}\n\n# User Instructions\n{content}"
            cleaned.append({"role": "system", "content": combined_sys})
            has_sys = False
            continue

        cleaned.append({"role": role, "content": content})

    return cleaned, hot_tools, cold_tools


# =====================================================================
# Main Orchestrator: process_request (/chat endpoint)
# =====================================================================

async def process_request(
    messages: List[Dict[str, Any]],
    app_tools: Optional[List[Dict[str, Any]]] = None,
    think_mode: bool = True,
    session_id: Optional[str] = None
) -> Tuple[RouterResponse, List[Dict[str, Any]]]:
    """
    Handles turn-based requests for /chat.
    - Probes epistemic confidence with MetacognitionEngine.
    - Executes multi-turn tool loops internally if load_tool is triggered.
    - If a client tool is called, returns RouterResponse with action="TOOL_CALL".
    """
    cleaned_messages, hot_tools, cold_tools = prepare_llm_messages(messages, app_tools)
    current_tool_list = {
        "tier1": [t["name"] for t in hot_tools],
        "tier2": list(cold_tools.keys())
    }

    # Epistemic probe on the last user message - run asynchronously in worker thread so Ollama is never delayed
    probe_task = None
    last_user_msg = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    if last_user_msg:
        def _probe_sync():
            try:
                router, _ = get_epistemic_router()
                if router:
                    metrics, _ = router.route_query(last_user_msg)
                    return {
                        "representation_strength": round(float(metrics.representation_strength), 4),
                        "epe_projection": round(float(metrics.epe_projection), 4),
                        "spectral_entropy": round(float(metrics.spectral_entropy), 4),
                        "is_known": bool(metrics.is_known),
                        "steered": False
                    }
            except Exception as e:
                print(f"[Metacognition probe error]: {e}")
            return None

        async def _run_probe():
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, _probe_sync)

        probe_task = asyncio.create_task(_run_probe())

    async def _get_metacog():
        if probe_task is None:
            return None
        if probe_task.done():
            return probe_task.result()
        try:
            return await asyncio.wait_for(asyncio.shield(probe_task), timeout=0.05)
        except Exception:
            return None

    # Tool calling loop
    max_loops = 4
    current_loop = 0
    executed_server_tool_cards = []
    spawned_background_task = None

    while current_loop < max_loops:
        current_loop += 1

        kwargs = {
            "model": MODEL_NAME,
            "messages": cleaned_messages,
            "stream": False,
            "keep_alive": "7m"
        }

        try:
            response = await _ollama_client.chat(**kwargs)
        except Exception as e:
            print(f"Ollama chat error: {e}")
            return RouterResponse(text=f"Error connecting to LLM: {e}", action="CONVERSATION"), messages

        message = response.get("message", {})
        raw_content = message.get("content", "")

        pre_tool_ack, tool_calls = parse_tool_calls(raw_content)

        if not tool_calls:
            # Conversational reply complete
            final_text = raw_content.strip()
            if executed_server_tool_cards:
                final_text = "\n".join(executed_server_tool_cards) + "\n" + final_text
            metacog_info = await _get_metacog()
            return RouterResponse(
                text=final_text,
                action="CONVERSATION",
                metacognition=metacog_info,
                background_task=spawned_background_task
            ), messages

        first_tool = tool_calls[0]

        # Case 0: Format error in tool call (e.g. missing parentheses like set_alarm hour=7)
        if first_tool.error:
            result_str = first_tool.error
            cleaned_messages.append({"role": "assistant", "content": raw_content})
            cleaned_messages.append({"role": "tool", "content": result_str})
            executed_server_tool_cards.append(
                f"<details>\n<summary>⚠️ Tool Format Error: {first_tool.name}</summary>\n{result_str}\n</details>"
            )
            continue

        # Case 1: load_tool (Handle internally)
        if first_tool.name == "load_tool":
            result_str, _ = execute_server_tool(first_tool.name, first_tool.args, cold_tools)
            cleaned_messages.append({"role": "assistant", "content": raw_content})
            cleaned_messages.append({"role": "tool", "content": result_str})
            continue

        # Check client tools
        client_tool_names = {t.get("name") or t.get("function", {}).get("name") for t in (app_tools or [])} | set(APP_TOOL_DEFINITIONS.keys())
        is_client_tool = first_tool.name in client_tool_names

        # Case 2: ask_antigravity (Server-side tool with 5-second timeout threshold)
        if not is_client_tool and first_tool.name == "ask_antigravity":
            task_desc = first_tool.args.get("task_description", "") or first_tool.args.get("command", "")
            task_id = f"ask_antigravity_{uuid.uuid4().hex[:8]}"
            _, worker_thread = dispatch_antigravity_task(task_desc, task_id=task_id)

            # Wait up to 5 seconds
            worker_thread.join(timeout=5.0)

            if not worker_thread.is_alive():
                # Finished within 5 seconds!
                task_data = BG_TASKS.get(task_id, {})
                out_result = task_data.get("result", "")
                if task_data.get("status") == "completed":
                    result_str = f'task_id="{task_id}", status="completed", result={json.dumps(out_result)}'
                else:
                    result_str = f'task_id="{task_id}", status="failed", error={json.dumps(out_result or "Execution failed")}'

                cleaned_messages.append({"role": "assistant", "content": raw_content})
                cleaned_messages.append({"role": "tool", "content": result_str})

                args_formatted = f'task_description = "{task_desc}"'
                executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
                executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: {first_tool.name}</summary>\n{out_result}\n</details>")
                continue
            else:
                # Took longer than 5 seconds: notify model that task is running in background!
                result_str = f'task_id="{task_id}", status="running"'
                cleaned_messages.append({"role": "assistant", "content": raw_content})
                cleaned_messages.append({"role": "tool", "content": result_str})

                args_formatted = f'task_description = "{task_desc}"'
                executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
                executed_server_tool_cards.append(f"<details>\n<summary>⏳ Background Task: {first_tool.name}</summary>\nTask started in background with ID `{task_id}`.\nExecution is running asynchronously.\n</details>")

                spawned_background_task = {
                    "id": task_id,
                    "name": "ask_antigravity",
                    "command": task_desc,
                    "status": "running"
                }
                continue

        # Case 2b: sys_exec (Server-side tool with 5-second timeout threshold)
        if not is_client_tool and first_tool.name == "sys_exec":
            cmd = first_tool.args.get("command", "") or first_tool.args.get("cmd", "")
            if not cmd:
                result_str = "Error: Empty command provided to sys_exec."
                cleaned_messages.append({"role": "assistant", "content": raw_content})
                cleaned_messages.append({"role": "tool", "content": result_str})
                continue

            task_id = f"sys_exec_{uuid.uuid4().hex[:8]}"
            _, worker_thread = dispatch_sys_exec_task(cmd, task_id=task_id)

            # Wait up to 5 seconds
            worker_thread.join(timeout=5.0)

            if not worker_thread.is_alive():
                # Finished within 5 seconds!
                task_data = BG_TASKS.get(task_id, {})
                out_result = task_data.get("result", "")
                if task_data.get("status") == "completed":
                    result_str = f'task_id="{task_id}", status="completed", result={json.dumps(out_result)}'
                else:
                    result_str = f'task_id="{task_id}", status="failed", error={json.dumps(out_result or "Execution failed")}'

                cleaned_messages.append({"role": "assistant", "content": raw_content})
                cleaned_messages.append({"role": "tool", "content": result_str})

                args_formatted = f'command = "{cmd}"'
                executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
                executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: {first_tool.name}</summary>\n{out_result}\n</details>")
                continue
            else:
                # Took longer than 5 seconds: notify model that task is running in background!
                result_str = f'task_id="{task_id}", status="running"'
                cleaned_messages.append({"role": "assistant", "content": raw_content})
                cleaned_messages.append({"role": "tool", "content": result_str})

                args_formatted = f'command = "{cmd}"'
                executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
                executed_server_tool_cards.append(f"<details>\n<summary>⏳ Background Task: {first_tool.name}</summary>\nTask started in background with ID `{task_id}`.\nExecution is running asynchronously.\n</details>")

                spawned_background_task = {
                    "id": task_id,
                    "name": "sys_exec",
                    "command": cmd,
                    "status": "running"
                }
                continue

        # Case 3: run_background_task delegation to ask_antigravity or sys_exec
        if not is_client_tool and first_tool.name == "run_background_task":
            target = first_tool.args.get("target_tool") or first_tool.args.get("tool") or first_tool.args.get("command") or ""
            tool_args = first_tool.args.get("tool_args") or first_tool.args.get("args") or {}
            if isinstance(tool_args, str):
                try:
                    tool_args = json.loads(tool_args)
                except Exception:
                    pass
            if target == "ask_antigravity" or "antigravity" in target:
                task_desc = tool_args.get("task_description") if isinstance(tool_args, dict) else ""
                task_desc = task_desc or first_tool.args.get("command") or target
                task_id = f"ask_antigravity_{uuid.uuid4().hex[:8]}"
                _, worker_thread = dispatch_antigravity_task(task_desc, task_id=task_id)

                worker_thread.join(timeout=5.0)

                if not worker_thread.is_alive():
                    task_data = BG_TASKS.get(task_id, {})
                    out_result = task_data.get("result", "")
                    result_str = f'task_id="{task_id}", status="completed", result={json.dumps(out_result)}'
                    cleaned_messages.append({"role": "assistant", "content": raw_content})
                    cleaned_messages.append({"role": "tool", "content": result_str})
                    executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: ask_antigravity</summary>\ntask_description = \"{task_desc}\"\n</details>")
                    executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: ask_antigravity</summary>\n{out_result}\n</details>")
                    continue
                else:
                    result_str = f'task_id="{task_id}", status="running"'
                    cleaned_messages.append({"role": "assistant", "content": raw_content})
                    cleaned_messages.append({"role": "tool", "content": result_str})
                    executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: ask_antigravity</summary>\ntask_description = \"{task_desc}\"\n</details>")
                    executed_server_tool_cards.append(f"<details>\n<summary>⏳ Background Task: ask_antigravity</summary>\nTask started in background with ID `{task_id}`.\nExecution is running asynchronously.\n</details>")
                    spawned_background_task = {
                        "id": task_id,
                        "name": "ask_antigravity",
                        "command": task_desc,
                        "status": "running"
                    }
                    continue
            elif target in ("sys_exec", "bash", "sh") or "sys_exec" in target:
                cmd = tool_args.get("command") if isinstance(tool_args, dict) else ""
                cmd = cmd or first_tool.args.get("command") or target
                task_id = f"sys_exec_{uuid.uuid4().hex[:8]}"
                _, worker_thread = dispatch_sys_exec_task(cmd, task_id=task_id)

                worker_thread.join(timeout=5.0)

                if not worker_thread.is_alive():
                    task_data = BG_TASKS.get(task_id, {})
                    out_result = task_data.get("result", "")
                    if task_data.get("status") == "completed":
                        result_str = f'task_id="{task_id}", status="completed", result={json.dumps(out_result)}'
                    else:
                        result_str = f'task_id="{task_id}", status="failed", error={json.dumps(out_result or "Execution failed")}'
                    cleaned_messages.append({"role": "assistant", "content": raw_content})
                    cleaned_messages.append({"role": "tool", "content": result_str})
                    executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: sys_exec</summary>\ncommand = \"{cmd}\"\n</details>")
                    executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: sys_exec</summary>\n{out_result}\n</details>")
                    continue
                else:
                    result_str = f'task_id="{task_id}", status="running"'
                    cleaned_messages.append({"role": "assistant", "content": raw_content})
                    cleaned_messages.append({"role": "tool", "content": result_str})
                    executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: sys_exec</summary>\ncommand = \"{cmd}\"\n</details>")
                    executed_server_tool_cards.append(f"<details>\n<summary>⏳ Background Task: sys_exec</summary>\nTask started in background with ID `{task_id}`.\nExecution is running asynchronously.\n</details>")
                    spawned_background_task = {
                        "id": task_id,
                        "name": "sys_exec",
                        "command": cmd,
                        "status": "running"
                    }
                    continue

        # Case 4: Other server-side tools (read_file, write_file, web_fetch, get_task_status, check_task_status, cancel_task)
        if not is_client_tool and first_tool.name in ("read_file", "write_file", "web_fetch", "get_task_status", "check_task_status", "cancel_task"):
            result_str, success = execute_server_tool(first_tool.name, first_tool.args, cold_tools)
            cleaned_messages.append({"role": "assistant", "content": raw_content})
            cleaned_messages.append({"role": "tool", "content": result_str})

            args_formatted = "\n".join(f"{k} = {v}" for k, v in first_tool.args.items()) or "No parameters"
            executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
            executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: {first_tool.name}</summary>\n{result_str}\n</details>")
            continue

        # Case 5: Client tool (e.g. toggle_flashlight, set_alarm, open_app)
        metacog_info = await _get_metacog()
        return RouterResponse(
            text=pre_tool_ack,
            action="TOOL_CALL",
            command=first_tool.name,
            parameters=first_tool.args,
            id=first_tool.id,
            metacognition=metacog_info,
            tool_list=current_tool_list
        ), messages

    final_text = raw_content.strip()
    if executed_server_tool_cards:
        final_text = "\n".join(executed_server_tool_cards) + "\n" + final_text

    metacog_info = await _get_metacog()
    return RouterResponse(
        text=final_text,
        action="CONVERSATION",
        metacognition=metacog_info,
        background_task=spawned_background_task,
        tool_list=current_tool_list
    ), messages


async def process_request_stream(
    messages: List[Dict[str, Any]],
    app_tools: Optional[List[Dict[str, Any]]] = None,
    think_mode: bool = True,
    session_id: Optional[str] = None
) -> AsyncGenerator[str, None]:
    """
    Streaming SSE version of process_request for /chat.
    Streams token deltas in real-time as Server-Sent Events:
      data: {"type": "chunk", "text": "..."}
      data: {"type": "tool_call", "action": "TOOL_CALL", ...}
      data: {"type": "done", "action": "CONVERSATION", ...}
    """
    cleaned_messages, hot_tools, cold_tools = prepare_llm_messages(messages, app_tools)
    current_tool_list = {
        "tier1": [t["name"] for t in hot_tools],
        "tier2": list(cold_tools.keys())
    }

    # Epistemic probe on the last user message - run asynchronously in worker thread so Ollama is never delayed
    probe_task = None
    last_user_msg = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    if last_user_msg:
        def _probe_sync():
            try:
                router, _ = get_epistemic_router()
                if router:
                    metrics, _ = router.route_query(last_user_msg)
                    return {
                        "representation_strength": round(float(metrics.representation_strength), 4),
                        "epe_projection": round(float(metrics.epe_projection), 4),
                        "spectral_entropy": round(float(metrics.spectral_entropy), 4),
                        "is_known": bool(metrics.is_known),
                        "steered": False
                    }
            except Exception as e:
                print(f"[Metacognition probe error]: {e}")
            return None

        async def _run_probe():
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, _probe_sync)

        probe_task = asyncio.create_task(_run_probe())

    async def _get_metacog():
        if probe_task is None:
            return None
        if probe_task.done():
            return probe_task.result()
        try:
            return await asyncio.wait_for(asyncio.shield(probe_task), timeout=0.05)
        except Exception:
            return None

    max_loops = 4
    current_loop = 0
    executed_server_tool_cards = []
    spawned_background_task = None

    while current_loop < max_loops:
        current_loop += 1

        kwargs = {
            "model": MODEL_NAME,
            "messages": cleaned_messages,
            "stream": True,
            "keep_alive": "7m"
        }

        try:
            stream = await _ollama_client.chat(**kwargs)
        except Exception as e:
            print(f"Ollama chat error in stream: {e}")
            err_data = {"type": "done", "action": "CONVERSATION", "text": f"Error connecting to LLM: {e}"}
            yield f"data: {json.dumps(err_data)}\n\n"
            return

        accumulated_content = ""
        tool_call_started = False

        async for chunk in stream:
            token = ""
            if isinstance(chunk, dict):
                token = chunk.get("message", {}).get("content", "")
            else:
                token = getattr(getattr(chunk, "message", None), "content", "")

            if not token:
                continue

            accumulated_content += token

            if "<tool_call>" in accumulated_content:
                tool_call_started = True

            if not tool_call_started:
                yield f"data: {json.dumps({'type': 'chunk', 'text': token})}\n\n"

        pre_tool_ack, tool_calls = parse_tool_calls(accumulated_content)

        if not tool_calls:
            # Conversational reply complete
            final_text = accumulated_content.strip()
            if executed_server_tool_cards:
                final_text = "\n".join(executed_server_tool_cards) + "\n" + final_text
            metacog_info = await _get_metacog()
            done_data = {
                "type": "done",
                "action": "CONVERSATION",
                "text": final_text,
                "metacognition": metacog_info,
                "background_task": spawned_background_task
            }
            yield f"data: {json.dumps(done_data)}\n\n"
            return

        first_tool = tool_calls[0]

        # Case 0: Format error in tool call
        if first_tool.error:
            result_str = first_tool.error
            cleaned_messages.append({"role": "assistant", "content": accumulated_content})
            cleaned_messages.append({"role": "tool", "content": result_str})
            executed_server_tool_cards.append(
                f"<details>\n<summary>⚠️ Tool Format Error: {first_tool.name}</summary>\n{result_str}\n</details>"
            )
            continue

        # Case 1: load_tool (Handle internally)
        if first_tool.name == "load_tool":
            result_str, _ = execute_server_tool(first_tool.name, first_tool.args, cold_tools)
            cleaned_messages.append({"role": "assistant", "content": accumulated_content})
            cleaned_messages.append({"role": "tool", "content": result_str})
            continue

        # Check client tools
        client_tool_names = {t.get("name") or t.get("function", {}).get("name") for t in (app_tools or [])} | set(APP_TOOL_DEFINITIONS.keys())
        is_client_tool = first_tool.name in client_tool_names

        # Case 2: ask_antigravity (Server-side tool)
        if not is_client_tool and first_tool.name == "ask_antigravity":
            task_desc = first_tool.args.get("task_description", "") or first_tool.args.get("command", "")
            task_id = f"ask_antigravity_{uuid.uuid4().hex[:8]}"
            _, worker_thread = dispatch_antigravity_task(task_desc, task_id=task_id)
            worker_thread.join(timeout=5.0)

            if not worker_thread.is_alive():
                task_data = BG_TASKS.get(task_id, {})
                out_result = task_data.get("result", "")
                if task_data.get("status") == "completed":
                    result_str = f'task_id="{task_id}", status="completed", result={json.dumps(out_result)}'
                else:
                    result_str = f'task_id="{task_id}", status="failed", error={json.dumps(out_result or "Execution failed")}'
                cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                cleaned_messages.append({"role": "tool", "content": result_str})
                args_formatted = f'task_description = "{task_desc}"'
                executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
                executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: {first_tool.name}</summary>\n{out_result}\n</details>")
                continue
            else:
                result_str = f'task_id="{task_id}", status="running"'
                cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                cleaned_messages.append({"role": "tool", "content": result_str})
                args_formatted = f'task_description = "{task_desc}"'
                executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
                executed_server_tool_cards.append(f"<details>\n<summary>⏳ Background Task: {first_tool.name}</summary>\nTask started in background with ID `{task_id}`.\nExecution is running asynchronously.\n</details>")
                spawned_background_task = {
                    "id": task_id,
                    "name": "ask_antigravity",
                    "command": task_desc,
                    "status": "running"
                }
                continue

        # Case 2b: sys_exec
        if not is_client_tool and first_tool.name == "sys_exec":
            cmd = first_tool.args.get("command", "") or first_tool.args.get("cmd", "")
            if not cmd:
                result_str = "Error: Empty command provided to sys_exec."
                cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                cleaned_messages.append({"role": "tool", "content": result_str})
                continue

            task_id = f"sys_exec_{uuid.uuid4().hex[:8]}"
            _, worker_thread = dispatch_sys_exec_task(cmd, task_id=task_id)
            worker_thread.join(timeout=5.0)

            if not worker_thread.is_alive():
                task_data = BG_TASKS.get(task_id, {})
                out_result = task_data.get("result", "")
                if task_data.get("status") == "completed":
                    result_str = f'task_id="{task_id}", status="completed", result={json.dumps(out_result)}'
                else:
                    result_str = f'task_id="{task_id}", status="failed", error={json.dumps(out_result or "Execution failed")}'
                cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                cleaned_messages.append({"role": "tool", "content": result_str})
                args_formatted = f'command = "{cmd}"'
                executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
                executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: {first_tool.name}</summary>\n{out_result}\n</details>")
                continue
            else:
                result_str = f'task_id="{task_id}", status="running"'
                cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                cleaned_messages.append({"role": "tool", "content": result_str})
                args_formatted = f'command = "{cmd}"'
                executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
                executed_server_tool_cards.append(f"<details>\n<summary>⏳ Background Task: {first_tool.name}</summary>\nTask started in background with ID `{task_id}`.\nExecution is running asynchronously.\n</details>")
                spawned_background_task = {
                    "id": task_id,
                    "name": "sys_exec",
                    "command": cmd,
                    "status": "running"
                }
                continue

        # Case 3: run_background_task delegation
        if not is_client_tool and first_tool.name == "run_background_task":
            target = first_tool.args.get("target_tool") or first_tool.args.get("tool") or first_tool.args.get("command") or ""
            tool_args = first_tool.args.get("tool_args") or first_tool.args.get("args") or {}
            if isinstance(tool_args, str):
                try:
                    tool_args = json.loads(tool_args)
                except Exception:
                    pass
            if target == "ask_antigravity" or "antigravity" in target:
                task_desc = tool_args.get("task_description") if isinstance(tool_args, dict) else ""
                task_desc = task_desc or first_tool.args.get("command") or target
                task_id = f"ask_antigravity_{uuid.uuid4().hex[:8]}"
                _, worker_thread = dispatch_antigravity_task(task_desc, task_id=task_id)
                worker_thread.join(timeout=5.0)

                if not worker_thread.is_alive():
                    task_data = BG_TASKS.get(task_id, {})
                    out_result = task_data.get("result", "")
                    result_str = f'task_id="{task_id}", status="completed", result={json.dumps(out_result)}'
                    cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                    cleaned_messages.append({"role": "tool", "content": result_str})
                    executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: ask_antigravity</summary>\ntask_description = \"{task_desc}\"\n</details>")
                    executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: ask_antigravity</summary>\n{out_result}\n</details>")
                    continue
                else:
                    result_str = f'task_id="{task_id}", status="running"'
                    cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                    cleaned_messages.append({"role": "tool", "content": result_str})
                    executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: ask_antigravity</summary>\ntask_description = \"{task_desc}\"\n</details>")
                    executed_server_tool_cards.append(f"<details>\n<summary>⏳ Background Task: ask_antigravity</summary>\nTask started in background with ID `{task_id}`.\nExecution is running asynchronously.\n</details>")
                    spawned_background_task = {
                        "id": task_id,
                        "name": "ask_antigravity",
                        "command": task_desc,
                        "status": "running"
                    }
                    continue
            elif target in ("sys_exec", "bash", "sh") or "sys_exec" in target:
                cmd = tool_args.get("command") if isinstance(tool_args, dict) else ""
                cmd = cmd or first_tool.args.get("command") or target
                task_id = f"sys_exec_{uuid.uuid4().hex[:8]}"
                _, worker_thread = dispatch_sys_exec_task(cmd, task_id=task_id)
                worker_thread.join(timeout=5.0)

                if not worker_thread.is_alive():
                    task_data = BG_TASKS.get(task_id, {})
                    out_result = task_data.get("result", "")
                    if task_data.get("status") == "completed":
                        result_str = f'task_id="{task_id}", status="completed", result={json.dumps(out_result)}'
                    else:
                        result_str = f'task_id="{task_id}", status="failed", error={json.dumps(out_result or "Execution failed")}'
                    cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                    cleaned_messages.append({"role": "tool", "content": result_str})
                    executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: sys_exec</summary>\ncommand = \"{cmd}\"\n</details>")
                    executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: sys_exec</summary>\n{out_result}\n</details>")
                    continue
                else:
                    result_str = f'task_id="{task_id}", status="running"'
                    cleaned_messages.append({"role": "assistant", "content": accumulated_content})
                    cleaned_messages.append({"role": "tool", "content": result_str})
                    executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: sys_exec</summary>\ncommand = \"{cmd}\"\n</details>")
                    executed_server_tool_cards.append(f"<details>\n<summary>⏳ Background Task: sys_exec</summary>\nTask started in background with ID `{task_id}`.\nExecution is running asynchronously.\n</details>")
                    spawned_background_task = {
                        "id": task_id,
                        "name": "sys_exec",
                        "command": cmd,
                        "status": "running"
                    }
                    continue

        # Case 4: Other server-side tools
        if not is_client_tool and first_tool.name in ("read_file", "write_file", "web_fetch", "get_task_status", "check_task_status", "cancel_task"):
            result_str, success = execute_server_tool(first_tool.name, first_tool.args, cold_tools)
            cleaned_messages.append({"role": "assistant", "content": accumulated_content})
            cleaned_messages.append({"role": "tool", "content": result_str})
            args_formatted = "\n".join(f"{k} = {v}" for k, v in first_tool.args.items()) or "No parameters"
            executed_server_tool_cards.append(f"<details>\n<summary>💻 Tool Call: {first_tool.name}</summary>\n{args_formatted}\n</details>")
            executed_server_tool_cards.append(f"<details>\n<summary>⚡ Tool Result: {first_tool.name}</summary>\n{result_str}\n</details>")
            continue

        # Case 5: Client tool (e.g. toggle_flashlight, set_alarm, open_app)
        metacog_info = await _get_metacog()
        tool_data = {
            "type": "tool_call",
            "action": "TOOL_CALL",
            "command": first_tool.name,
            "parameters": first_tool.args,
            "id": first_tool.id or str(uuid.uuid4()),
            "metacognition": metacog_info,
            "tool_list": current_tool_list
        }
        yield f"data: {json.dumps(tool_data)}\n\n"
        return

    final_text = accumulated_content.strip()
    if executed_server_tool_cards:
        final_text = "\n".join(executed_server_tool_cards) + "\n" + final_text
    metacog_info = await _get_metacog()
    done_data = {
        "type": "done",
        "action": "CONVERSATION",
        "text": final_text,
        "metacognition": metacog_info,
        "background_task": spawned_background_task,
        "tool_list": current_tool_list
    }
    yield f"data: {json.dumps(done_data)}\n\n"


# =====================================================================
# OpenAI API Specification Handlers (/v1/chat/completions, /v1/models)
# =====================================================================

class OpenAIFunctionCall(BaseModel):
    name: str
    arguments: str

class OpenAIToolCall(BaseModel):
    id: str
    type: str = "function"
    function: OpenAIFunctionCall

class OpenAIMessage(BaseModel):
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[OpenAIToolCall]] = None

class OpenAIChoice(BaseModel):
    index: int = 0
    message: OpenAIMessage
    finish_reason: str = "stop"

class OpenAIUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class OpenAIChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[OpenAIChoice]
    usage: OpenAIUsage
    metacognition: Optional[Dict[str, Any]] = None


async def openai_chat_completion_non_stream(
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    think_mode: bool = True
) -> Dict[str, Any]:
    """Generates non-streaming OpenAI Chat Completion response."""
    cleaned_messages, hot_tools, cold_tools = prepare_llm_messages(messages, tools)

    # Epistemic probe
    metacog_info = None
    last_user_msg = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    router, _ = get_epistemic_router()
    if router and last_user_msg:
        try:
            metrics, _ = router.route_query(last_user_msg)
            metacog_info = {
                "representation_strength": round(float(metrics.representation_strength), 4),
                "epe_projection": round(float(metrics.epe_projection), 4),
                "spectral_entropy": round(float(metrics.spectral_entropy), 4),
                "is_known": bool(metrics.is_known),
                "steered": False  # Steering disabled: probing only
            }
        except Exception:
            pass

    kwargs = {
        "model": model or MODEL_NAME,
        "messages": cleaned_messages,
        "stream": False,
        "keep_alive": "7m"
    }

    resp = await _ollama_client.chat(**kwargs)
    raw_content = resp.get("message", {}).get("content", "")

    pre_tool_ack, parsed_calls = parse_tool_calls(raw_content)
    comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    if parsed_calls:
        openai_tool_calls = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.args)
                }
            }
            for tc in parsed_calls
        ]
        return {
            "id": comp_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model or MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": pre_tool_ack if pre_tool_ack else None,
                        "tool_calls": openai_tool_calls
                    },
                    "finish_reason": "tool_calls"
                }
            ],
            "usage": {
                "prompt_tokens": len(json.dumps(cleaned_messages)) // 4,
                "completion_tokens": len(raw_content) // 4,
                "total_tokens": (len(json.dumps(cleaned_messages)) + len(raw_content)) // 4
            },
            "metacognition": metacog_info
        }

    return {
        "id": comp_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model or MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": raw_content.strip()
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": len(json.dumps(cleaned_messages)) // 4,
            "completion_tokens": len(raw_content) // 4,
            "total_tokens": (len(json.dumps(cleaned_messages)) + len(raw_content)) // 4
        },
        "metacognition": metacog_info
    }


async def openai_chat_completion_stream(
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    think_mode: bool = True
) -> AsyncGenerator[str, None]:
    """Streams OpenAI Server-Sent Events (SSE)."""
    cleaned_messages, hot_tools, cold_tools = prepare_llm_messages(messages, tools)
    comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created_time = int(time.time())

    kwargs = {
        "model": model or MODEL_NAME,
        "messages": cleaned_messages,
        "stream": True,
        "keep_alive": "7m"
    }

    stream = await _ollama_client.chat(**kwargs)
    accumulated_content = ""

    async for chunk in stream:
        token = ""
        if isinstance(chunk, dict):
            token = chunk.get("message", {}).get("content", "")
        else:
            token = getattr(getattr(chunk, "message", None), "content", "")

        if not token:
            continue

        accumulated_content += token

        # If token does not start a tool call, stream delta
        if "<tool_call>" not in accumulated_content:
            data = {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created_time,
                "model": model or MODEL_NAME,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": token},
                        "finish_reason": None
                    }
                ]
            }
            yield f"data: {json.dumps(data)}\n\n"

    # End of stream check for tool calls
    _, parsed_calls = parse_tool_calls(accumulated_content)
    if parsed_calls:
        openai_tool_calls = [
            {
                "index": i,
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.args)
                }
            }
            for i, tc in enumerate(parsed_calls)
        ]
        tool_chunk = {
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created_time,
            "model": model or MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": openai_tool_calls},
                    "finish_reason": "tool_calls"
                }
            ]
        }
        yield f"data: {json.dumps(tool_chunk)}\n\n"
    else:
        finish_chunk = {
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created_time,
            "model": model or MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }
            ]
        }
        yield f"data: {json.dumps(finish_chunk)}\n\n"

    yield "data: [DONE]\n\n"


async def get_available_models_list() -> Dict[str, Any]:
    """Returns list of models available in Ollama."""
    try:
        models_data = await _ollama_client.list()
        raw_list = getattr(models_data, "models", []) if hasattr(models_data, "models") else models_data.get("models", [])
        model_items = []
        for m in raw_list:
            name = getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None) or (m.get("name") if isinstance(m, dict) else None) or str(m)
            if name:
                model_items.append({
                    "id": name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "ollama"
                })
        if not any(m["id"] == MODEL_NAME for m in model_items):
            model_items.insert(0, {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "kion"
            })
        return {"object": "list", "data": model_items}
    except Exception as e:
        return {
            "object": "list",
            "data": [
                {"id": MODEL_NAME, "object": "model", "created": int(time.time()), "owned_by": "kion"}
            ]
        }
