import re
import os
import uuid
import difflib
import httpx
import asyncio
import json
import base64
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel
import numpy as np
from fastapi import FastAPI, BackgroundTasks, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from concurrent.futures import ThreadPoolExecutor

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
CONTINUAL_DATASET_PATH = WORKSPACE_ROOT / "backend" / "data" / "learning" / "continual_conversations.json"

from backend.llm.router import (
    process_request,
    process_request_stream,
    openai_chat_completion_non_stream,
    openai_chat_completion_stream,
    get_available_models_list,
    get_epistemic_router,
    _ollama_client,
    MODEL_NAME,
    get_background_task,
    get_all_background_tasks,
    cancel_background_task
)
from backend.audio.tts import (
    generate_mp3_audio,
    generate_pcm_bytes,
    get_pipeline,
    cancelled_sessions,
    list_available_voices,
    set_voice_mode,
    USE_KOKOCLONE
)

from backend.memory.db import save_session_memory, search_memory, delete_session_memory

app = FastAPI(title="Kion AI Backend Server", description="Ki0n Cognitive Assistant Backend with OpenAI API compatibility")

# Thread pool for TTS generation
_tts_pool = ThreadPoolExecutor(max_workers=2)

ENABLE_BACKEND_STT = os.environ.get("ENABLE_STT", "false").lower() in ("true", "1", "yes")
whisper_model: Any = None

def get_whisper_model() -> Any:
    global whisper_model
    if not ENABLE_BACKEND_STT:
        return None
    if whisper_model is None:
        print("Loading Faster-Whisper (small.en) onto CPU (int8)...")
        from faster_whisper import WhisperModel
        whisper_model = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=4)
        print("Faster-Whisper loaded successfully.")
    return whisper_model

def transcribe_audio(audio_data: np.ndarray) -> str:
    model = get_whisper_model()
    if model is None:
        return ""
    segments, info = model.transcribe(
        audio_data,
        beam_size=1,
        vad_filter=True
    )
    segments_list = list(segments)
    return "".join(seg.text for seg in segments_list).strip()

async def run_transcription(audio_bytes: bytearray) -> str:
    if not ENABLE_BACKEND_STT:
        return ""
    try:
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, transcribe_audio, audio_np)
        return text
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""

def clean_for_tts(text: str) -> str:
    """Cleans text of markup, emotion tags, code blocks, and markdown before TTS synthesis."""
    if not text:
        return ""
    t = re.sub(r"<details>.*?</details>", "", text, flags=re.DOTALL)
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL)
    t = re.sub(r"```.*?```", "code block", t, flags=re.DOTALL)
    t = re.sub(r"\[[a-zA-Z0-9_\-\+]+=[0-9\.]+\]", "", t)
    t = re.sub(r"[*_`#~]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def extract_ready_sentences(buffer: str) -> Tuple[List[str], str]:
    """
    Extracts complete sentences from accumulated streaming LLM buffer.
    Splits on hard punctuation ('.', '!', '?', '\n') immediately,
    and on soft punctuation (',', ';', ':', '—', ' - ') if length is >= 20 characters.
    """
    sentences = []
    current = buffer
    hard_puncs = ['.', '!', '?', '\n']
    soft_puncs = [',', ';', ':', '—', ' - ']
    min_soft_len = 20

    while True:
        hard_indices = [(current.find(p), p) for p in hard_puncs if current.find(p) != -1]
        soft_indices = [(current.find(p), p) for p in soft_puncs if current.find(p) != -1 and current.find(p) >= min_soft_len]
        candidates = hard_indices + soft_indices
        if not candidates:
            break
        split_pos, punc = min(candidates, key=lambda x: x[0])
        end_idx = split_pos + len(punc)
        candidate_sentence = current[:end_idx].strip()
        current = current[end_idx:]

        cleaned = clean_for_tts(candidate_sentence)
        if cleaned and any(c.isalnum() for c in cleaned):
            sentences.append(cleaned)

    return sentences, current

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
REQUEST_LOG_FILE = os.path.join(LOG_DIR, "requests.log")


@app.middleware("http")
async def log_requests_middleware(request: Request, call_next):
    """Logs full request details (method, path, headers, payload) to logs/requests.log."""
    req_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    client_ip = request.client.host if request.client else "unknown"
    method = request.method
    path = request.url.path

    # Read body bytes (Starlette automatically caches this in request._body)
    body_bytes = await request.body()

    body_str = body_bytes.decode("utf-8", errors="replace")
    if body_str:
        try:
            body_json = json.loads(body_str)
            body_formatted = json.dumps(body_json, indent=2)
        except Exception:
            body_formatted = body_str
    else:
        body_formatted = "<empty body>"

    start_time = time.time()
    response = await call_next(request)
    duration_ms = round((time.time() - start_time) * 1000, 2)

    log_entry = (
        f"\n{'='*80}\n"
        f"[{req_time}] {method} {path} | Client: {client_ip} | Status: {response.status_code} | Duration: {duration_ms}ms\n"
        f"--- HEADERS ---\n"
        f"Content-Type: {request.headers.get('content-type', 'none')}\n"
        f"User-Agent: {request.headers.get('user-agent', 'none')}\n"
        f"--- REQUEST BODY ---\n"
        f"{body_formatted}\n"
        f"{'='*80}\n"
    )

    try:
        with open(REQUEST_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(log_entry)
            f.flush()
    except Exception as e:
        print(f"Error writing to request log: {e}")

    return response

@app.on_event("startup")
async def warmup_tts():
    """Pre-warm Kokoro TTS engine."""
    print("Preloading Kokoro TTS...")
    try:
        get_pipeline()
        print("Kokoro TTS preloaded successfully!")
    except Exception as e:
        print(f"TTS preload skipped or failed: {e}")


@app.on_event("startup")
async def warmup_stt():
    """Pre-warm Faster-Whisper STT in a worker thread if enabled."""
    if not ENABLE_BACKEND_STT:
        print("Backend STT (Faster-Whisper) is disabled (start with --with-stt to enable).")
        return
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, get_whisper_model)
        print("Faster-Whisper STT preloaded successfully!")
    except Exception as e:
        print(f"Whisper preload error: {e}")


@app.on_event("startup")
async def warmup_ollama():
    """Pre-load the fine-tuned Ki0n LLM into memory for instant TTFT."""
    if os.environ.get("LLM_BACKEND", "ollama") != "ollama":
        return

    async def _do_warmup():
        print(f"Warming up Ollama model: {MODEL_NAME}...")
        try:
            await _ollama_client.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are Kion."},
                    {"role": "user", "content": "warmup"}
                ],
                stream=False,
                keep_alive="7m",
                options={"num_ctx": 4096}
            )
            print(f"Ollama warmup complete — {MODEL_NAME} is active in RAM.")
        except Exception as e:
            print(f"Ollama warmup failed (non-fatal, will load on first request): {e}")

    asyncio.create_task(_do_warmup())

@app.on_event("shutdown")
async def shutdown_ollama():
    """Unload LLM when stopping server."""
    if os.environ.get("LLM_BACKEND", "ollama") != "ollama":
        return
    try:
        await _ollama_client.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "unload"}],
            keep_alive=0
        )
        print("Ollama model successfully unloaded from RAM.")
    except Exception as e:
        print(f"Failed unloading model: {e}")


# =====================================================================
# OpenAI Compatible Endpoints
# =====================================================================

class OpenAIChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    stream: Optional[bool] = False
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9

@app.post("/v1/chat/completions")
async def openai_chat_completions_endpoint(request: OpenAIChatCompletionRequest):
    """
    OpenAI-compatible Chat Completions endpoint.
    Supports streaming Server-Sent Events (SSE) and non-streaming responses.
    """
    model_name = request.model or MODEL_NAME
    if request.stream:
        generator = openai_chat_completion_stream(
            model=model_name,
            messages=request.messages,
            tools=request.tools,
            temperature=request.temperature or 0.7,
            top_p=request.top_p or 0.9
        )
        return StreamingResponse(generator, media_type="text/event-stream")
    else:
        resp = await openai_chat_completion_non_stream(
            model=model_name,
            messages=request.messages,
            tools=request.tools,
            temperature=request.temperature or 0.7,
            top_p=request.top_p or 0.9
        )
        return JSONResponse(content=resp)

@app.get("/v1/models")
async def openai_models_endpoint():
    """OpenAI-compatible models catalog endpoint."""
    models_catalog = await get_available_models_list()
    return JSONResponse(content=models_catalog)


# =====================================================================
# Nia Android App & Direct Chat Endpoints
# =====================================================================

class ChatRequest(BaseModel):
    text: str
    history: List[Dict[str, Any]] = []
    stream: Optional[bool] = False
    generate_audio: Optional[bool] = False
    prefill: Optional[Dict[str, str]] = None
    ephemeral_message: Optional[Dict[str, str]] = None
    client_tools: Optional[List[Dict[str, Any]]] = None

class ChatResponse(BaseModel):
    text: str
    audio_url: Optional[str] = None
    action: str
    command: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    id: Optional[str] = None
    metacognition: Optional[Dict[str, Any]] = None
    background_task: Optional[Dict[str, Any]] = None
    tool_list: Optional[Dict[str, List[str]]] = None

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Direct HTTP chat endpoint used by the Nia Android application.
    Conditioned on Ki0n tiered tool calling & epistemic metacognition.
    Supports token streaming via Server-Sent Events (SSE) when stream=True.
    """
    context = list(request.history)
    if request.text:
        last_msg = context[-1] if context else None
        if not (last_msg and last_msg.get("role") == "user" and last_msg.get("content", "").strip() == request.text.strip()):
            context.append({"role": "user", "content": request.text})
    if request.ephemeral_message:
        context.append(request.ephemeral_message)
    if request.prefill:
        context.append(request.prefill)

    # Fast SSE Streaming response
    if request.stream:
        generator = process_request_stream(
            context,
            app_tools=request.client_tools,
            session_id="nia_chat"
        )
        return StreamingResponse(generator, media_type="text/event-stream")

    router_response, _ = await process_request(
        context,
        app_tools=request.client_tools,
        session_id="nia_chat"
    )


    response_data = ChatResponse(
        text=router_response.text,
        action=router_response.action,
        command=router_response.command,
        parameters=router_response.parameters,
        id=router_response.id,
        metacognition=router_response.metacognition,
        background_task=router_response.background_task,
        tool_list=router_response.tool_list
    )

    # Optional speech synthesis ONLY when explicitly requested (disabled by default for chat)
    if request.generate_audio and router_response.action == "CONVERSATION" and router_response.text:
        try:
            spoken_text = re.sub(r"<details>.*?</details>", "", router_response.text, flags=re.DOTALL)
            spoken_text = re.sub(r"<think>.*?</think>", "", spoken_text, flags=re.DOTALL)
            spoken_text = re.sub(r"```.*?```", "", spoken_text, flags=re.DOTALL).strip()
            if spoken_text:
                mp3_path = generate_mp3_audio(spoken_text)
                filename = os.path.basename(mp3_path)
                # Use Tailscale or localhost host IP
                host_ip = os.environ.get("KION_HOST_IP", "127.0.0.1")
                response_data.audio_url = f"http://{host_ip}:8000/audio/{filename}"
        except Exception as e:
            print(f"TTS generation error (skipped): {e}")

    return response_data


# =====================================================================
# Background Task Registry Endpoints
# =====================================================================

@app.get("/tasks")
async def list_tasks_endpoint():
    """Returns all tracked background tasks spawned on this host."""
    return {"tasks": get_all_background_tasks()}

@app.get("/tasks/{task_id}")
async def get_task_status_endpoint(task_id: str):
    """Returns the current execution status and output for a given background task."""
    task = get_background_task(task_id)
    if not task:
        return JSONResponse(status_code=404, content={"error": "Task not found", "task_id": task_id})
    return {
        "id": task["task_id"],
        "name": task["name"],
        "command": task["command"],
        "status": task["status"],
        "duration": task.get("duration"),
        "result": task.get("result")
    }

@app.post("/tasks/{task_id}/cancel")
async def cancel_task_endpoint(task_id: str):
    """Cancels a running background task."""
    cancelled = cancel_background_task(task_id)
    if not cancelled:
        return JSONResponse(status_code=404, content={"error": "Task not found", "task_id": task_id})
    return {"status": "cancelled", "task_id": task_id}


# =====================================================================
# Auxiliary Endpoints: Sandbox, Audio, and Chroma Memory RAG
# =====================================================================

class SandboxRequest(BaseModel):
    command: str

@app.post("/sandbox")
def sandbox_endpoint(request: SandboxRequest):
    print(f"[DEBUG][SANDBOX] Executing command: {request.command}")
    from backend.tools.sandbox import run_in_sandbox
    output = run_in_sandbox(request.command)
    return {"result": output}

class ExecuteToolRequest(BaseModel):
    tool: str
    parameters: Dict[str, Any] = {}

@app.post("/tools/execute")
async def execute_tool_endpoint(req: ExecuteToolRequest):
    """Executes a server-side tool on demand and returns the result."""
    from backend.llm.router import execute_server_tool, BASELINE_COLD_REGISTRY, DEFAULT_APP_COLD_REGISTRY
    cold_tools = dict(BASELINE_COLD_REGISTRY)
    cold_tools.update(DEFAULT_APP_COLD_REGISTRY)
    result_str, success = execute_server_tool(req.tool, req.parameters, cold_tools)
    return {"status": "completed" if success else "failed", "result": result_str}

@app.get("/audio/{filename}")
async def get_audio(filename: str, background_tasks: BackgroundTasks):
    file_path = f"/tmp/{filename}"
    if os.path.exists(file_path):
        background_tasks.add_task(os.remove, file_path)
        return FileResponse(file_path, media_type="audio/mpeg")
    return JSONResponse(status_code=404, content={"message": "Audio not found"})

@app.post("/memory/search")
async def api_search_memory(request: Request):
    """Semantic search over conversation memory."""
    try:
        data = await request.json()
        query = data.get("query", "")
        limit = data.get("limit", 5)
        results = await search_memory(query, limit)
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}

@app.get("/health")
async def health_check():
    """Health check endpoint to quickly test server availability."""
    return {"status": "ok"}

@app.delete("/memory/session/{session_id}")
async def api_delete_memory(session_id: str):
    """Deletes all memory records and continual conversation entry for a given session."""
    try:
        await delete_session_memory(session_id)

        # Also clean up continual conversation dataset if present
        target_ids = {session_id, f"continual_{session_id}"}
        if CONTINUAL_DATASET_PATH.exists():
            try:
                with open(CONTINUAL_DATASET_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    filtered = [obj for obj in data if obj.get("id") not in target_ids]
                    if len(filtered) != len(data):
                        with open(CONTINUAL_DATASET_PATH, "w", encoding="utf-8") as f:
                            json.dump(filtered, f, indent=2, ensure_ascii=False)
                        print(f"🗑️ [Continual Learning] Removed deleted session from {CONTINUAL_DATASET_PATH}")
            except Exception as ex:
                print(f"Warning: could not clean continual dataset on delete: {ex}")

        return {"success": True}
    except Exception as e:
        return {"error": str(e)}


# =====================================================================
# Continual Learning & Metacognitive Probing Endpoints
# =====================================================================

class ContinualMessageItem(BaseModel):
    role: str
    content: str
    old_content: Optional[str] = None
    original_content: Optional[str] = None
    rejected_content: Optional[str] = None

class SaveContinualConversationRequest(BaseModel):
    conversation_id: Optional[str] = None
    messages: List[ContinualMessageItem]
    tool_list: Optional[Dict[str, List[str]]] = None
    client_tools: Optional[List[Dict[str, Any]]] = None

def align_and_merge_turns(
    new_turns: List[Dict[str, Any]],
    old_turns: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """
    Aligns incoming conversation turns with previously stored conversation turns.
    When a turn was edited in the app, the old/rejected response is preserved
    in `old_content` right next to the new `content` response so preference pairs
    (chosen vs. rejected) can be extracted for reward modeling and DPO training.
    """
    if not old_turns:
        return new_turns

    old_sigs = [f"{m.get('role', '')}::{m.get('content', '').strip()}" for m in old_turns]
    new_sigs = [f"{m.get('role', '')}::{m.get('content', '').strip()}" for m in new_turns]

    matcher = difflib.SequenceMatcher(None, old_sigs, new_sigs)
    opcodes = matcher.get_opcodes()

    result_turns = [dict(t) for t in new_turns]

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            # Exact match: carry over any existing old_content from prior edits
            for old_idx, new_idx in zip(range(i1, i2), range(j1, j2)):
                old_m = old_turns[old_idx]
                new_m = result_turns[new_idx]
                if "old_content" in old_m and "old_content" not in new_m:
                    new_m["old_content"] = old_m["old_content"]
        elif tag == "replace":
            old_slice = old_turns[i1:i2]
            new_slice_indices = list(range(j1, j2))

            if len(old_slice) == len(new_slice_indices):
                for old_m, new_idx in zip(old_slice, new_slice_indices):
                    new_m = result_turns[new_idx]
                    if "old_content" not in new_m and new_m.get("role") == old_m.get("role"):
                        # If previously edited, retain the original response before edits
                        prior_old = old_m.get("old_content")
                        if prior_old:
                            new_m["old_content"] = prior_old
                        elif new_m.get("content", "").strip() != old_m.get("content", "").strip():
                            new_m["old_content"] = old_m.get("content", "")
            else:
                used_old = set()
                for new_idx in new_slice_indices:
                    new_m = result_turns[new_idx]
                    if "old_content" in new_m:
                        continue
                    matched_old = None
                    for o_idx, old_m in enumerate(old_slice):
                        if o_idx not in used_old and old_m.get("role") == new_m.get("role"):
                            matched_old = old_m
                            used_old.add(o_idx)
                            break
                    if matched_old:
                        prior_old = matched_old.get("old_content")
                        if prior_old:
                            new_m["old_content"] = prior_old
                        elif new_m.get("content", "").strip() != matched_old.get("content", "").strip():
                            new_m["old_content"] = matched_old.get("content", "")

    return result_turns

@app.post("/continual/save_conversation")
async def save_continual_conversation_endpoint(req: SaveContinualConversationRequest):
    """
    Saves or updates a reviewed/edited multi-turn conversation into
    backend/data/learning/continual_conversations.json in canonical Ki0n JSON format.
    Preserves original responses in `old_content` when an assistant reply is edited.
    """
    conv = []
    emotions = []
    for m in req.messages:
        role = m.role.strip()
        if role == "system":
            continue
        content = m.content.strip()
        if not content:
            continue
        kion_role = "kion" if role in ("assistant", "kion") else role
        turn_entry: Dict[str, Any] = {"role": kion_role, "content": content}
        explicit_old = m.old_content or m.original_content or m.rejected_content
        if explicit_old and explicit_old.strip():
            turn_entry["old_content"] = explicit_old.strip()
        if conv and conv[-1]["role"] == kion_role and kion_role != "tool":
            conv[-1]["content"] = f"{conv[-1]['content']} {content}".strip()
            if "old_content" in turn_entry or "old_content" in conv[-1]:
                prev_old = conv[-1].get("old_content", conv[-1]["content"])
                new_old = turn_entry.get("old_content", content)
                conv[-1]["old_content"] = f"{prev_old} {new_old}".strip()
        else:
            conv.append(turn_entry)
        if kion_role == "kion":
            emo_tags = re.findall(r"\[([a-zA-Z0-9_\-\+]+=[0-9\.]+)\]", content)
            emo_names = [e.split("=")[0].strip() for e in emo_tags]
            emotions.append(emo_names)

    if len(conv) < 2:
        return JSONResponse(status_code=400, content={"error": "Conversation must contain at least 2 turns (e.g. user & assistant)."})

    raw_id = req.conversation_id or uuid.uuid4().hex[:8]
    entry_id = f"continual_{raw_id}" if not raw_id.startswith("continual_") else raw_id

    try:
        CONTINUAL_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing_items = []
        old_item = None
        if CONTINUAL_DATASET_PATH.exists():
            try:
                with open(CONTINUAL_DATASET_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for obj in data:
                            obj_id = obj.get("id")
                            if obj_id in (entry_id, raw_id) or (isinstance(obj_id, str) and (obj_id.endswith(raw_id) or raw_id.endswith(obj_id.replace("continual_", "")))):
                                old_item = obj
                            else:
                                existing_items.append(obj)
            except Exception:
                existing_items = []
                old_item = None

        if old_item:
            conv = align_and_merge_turns(conv, old_item.get("conversation", []))

        has_tool = any("<tool_call>" in m["content"] for m in conv)
        turn_count = max(1, len(conv) // 2)
        has_human_edit = any("old_content" in m for m in conv)

        category = old_item.get("category", "casual_everyday_conversation") if old_item else "casual_everyday_conversation"
        sub_category = old_item.get("sub_category", "conversational_clarification") if old_item else "conversational_clarification"

        # Determine tool_list metadata (tier1 hot tools and tier2 cold capabilities currently in system prompt)
        if req.tool_list:
            tool_list = req.tool_list
        else:
            from backend.llm.router import prepare_llm_messages
            _, hot_tools, cold_tools = prepare_llm_messages([], app_tools=req.client_tools)
            tool_list = {
                "tier1": [t["name"] for t in hot_tools],
                "tier2": list(cold_tools.keys())
            }

        item = {
            "id": entry_id,
            "category": category,
            "sub_category": sub_category,
            "turn_count": turn_count,
            "has_tool_call": has_tool,
            "has_pre_tool_ack": False,
            "intra_sentence_shift": False,
            "has_human_edit": has_human_edit,
            "tool_list": tool_list,
            "emotions": emotions,
            "conversation": conv,
            "updated_at": time.time()
        }

        existing_items.append(item)
        with open(CONTINUAL_DATASET_PATH, "w", encoding="utf-8") as f:
            json.dump(existing_items, f, indent=2, ensure_ascii=False)

        print(f"💾 [Continual Learning] Conversation saved to {CONTINUAL_DATASET_PATH} (id={entry_id}, turns={turn_count}, edited={has_human_edit})")
        return {
            "status": "success",
            "id": entry_id,
            "turns": len(conv),
            "has_human_edit": has_human_edit,
            "file": str(CONTINUAL_DATASET_PATH)
        }
    except Exception as e:
        print(f"Error saving continual conversation: {e}")
        return JSONResponse(status_code=500, content={"error": f"Failed saving to continual dataset: {str(e)}"})


class MetacognitionProbeRequest(BaseModel):
    text: str

@app.post("/metacognition/probe")
async def metacognition_probe_endpoint(req: MetacognitionProbeRequest):
    """
    Direct probe of epistemic representation strength and spectral entropy for a given text.
    """
    router, _ = get_epistemic_router()
    if not router or not req.text:
        return JSONResponse(content={"metacognition": None})
    try:
        metrics, _ = router.route_query(req.text)
        metacog_info = {
            "representation_strength": round(float(metrics.representation_strength), 4),
            "epe_projection": round(float(metrics.epe_projection), 4),
            "spectral_entropy": round(float(metrics.spectral_entropy), 4),
            "is_known": bool(metrics.is_known),
            "steered": False
        }
        return JSONResponse(content={"metacognition": metacog_info})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Metacognition probe error: {str(e)}"})


# =====================================================================
# Voice Configuration & Settings Endpoints
# =====================================================================

class VoiceSettingsRequest(BaseModel):
    use_kokoclone: Optional[bool] = None
    voice: Optional[str] = None
    ref_voice: Optional[str] = None

@app.get("/voice/settings")
async def get_voice_settings_endpoint():
    """Returns the available Kokoro native voices and KokoClone cloned voice targets."""
    return JSONResponse(content=list_available_voices())

@app.post("/voice/settings")
async def update_voice_settings_endpoint(req: VoiceSettingsRequest):
    """Updates active voice mode (Kokoro native vs KokoClone) and target voice."""
    if req.use_kokoclone is not None or req.voice or req.ref_voice:
        set_voice_mode(
            req.use_kokoclone if req.use_kokoclone is not None else USE_KOKOCLONE,
            voice=req.voice,
            ref_voice=req.ref_voice
        )
    return JSONResponse(content=list_available_voices())


# =====================================================================
# Real-Time Voice WebSocket: /ws/voice_chat
# =====================================================================

@app.websocket("/ws/voice_chat")
async def voice_chat_websocket(websocket: WebSocket):
    """
    High-speed, full-duplex WebSocket endpoint for real-time conversational speech.
    Supports Whisper STT, streaming LLM inference, sentence-level pipelined TTS
    (native Kokoro or KokoClone voice conversion), and interactive client tool execution.
    """
    await websocket.accept()

    # Priority queue to prevent Starlette ASGI concurrent write exceptions
    ws_write_queue = asyncio.PriorityQueue()
    ws_write_counter = 0

    async def ws_writer():
        try:
            while True:
                priority, cnt, msg = await ws_write_queue.get()
                if msg is None:
                    break
                await websocket.send_text(json.dumps(msg))
                ws_write_queue.task_done()
        except Exception:
            pass

    ws_writer_task = asyncio.create_task(ws_writer())

    async def safe_send_json(msg: Dict[str, Any], priority: int = 2):
        nonlocal ws_write_counter
        ws_write_counter += 1
        await ws_write_queue.put((priority, ws_write_counter, msg))

    session_id = str(uuid.uuid4())
    active_sessions[session_id] = {
        "websocket": websocket,
        "ws_write_queue": ws_write_queue,
        "futures": {}
    }
    print(f"🎙️ [WS Connected] Voice session started: {session_id}")

    try:
        init_msg = await websocket.receive_json()
    except Exception as e:
        print(f"Failed to receive init message: {e}")
        active_sessions.pop(session_id, None)
        await websocket.close()
        return

    history = init_msg.get("history", [])
    app_tools = init_msg.get("tools", [])
    is_wake_word = init_msg.get("is_wake_word", False)
    is_ping = init_msg.get("ping", False)
    system_event = init_msg.get("system_event")
    prefill = init_msg.get("prefill")

    session_voice = init_msg.get("voice")
    session_clone = init_msg.get("use_kokoclone")
    session_ref_voice = init_msg.get("clone_voice")

    final_user_text = ""
    context = []

    if prefill:
        print(f"[WS] Prefill received. Bypassing STT.")
        context = list(history) + [prefill]
    elif system_event:
        print(f"[WS] System event received. Bypassing STT: {system_event}")
        final_user_text = system_event
        context = list(history) + [{"role": "tool", "content": final_user_text}]
    elif is_ping:
        print(f"[WS] Ping session initiated.")
        context = list(history)
    else:
        try:
            audio_buffer = bytearray()
            interrupted_messages = []

            while True:
                data = await websocket.receive()
                if data.get("type") == "websocket.disconnect":
                    print(f"WS client disconnected during STT (session: {session_id})")
                    break

                if data.get("bytes"):
                    audio_buffer.extend(data["bytes"])
                elif data.get("text"):
                    try:
                        msg_data = json.loads(data["text"])
                        if msg_data.get("text") == "stop":
                            client_stt_text = msg_data.get("user_text") or msg_data.get("transcription")
                            if client_stt_text:
                                final_user_text = client_stt_text.strip()
                                print(f"📱 [App STT] Received Moonshine transcription: '{final_user_text}'")
                            elif interrupted_messages:
                                print(f"📱 [App STT] Received transcription via append_context ({len(interrupted_messages)} msgs)")
                            elif len(audio_buffer) > 0:
                                t0 = time.time()
                                final_user_text = await run_transcription(audio_buffer)
                                t1 = time.time()
                                print(f"💻 [Laptop STT] Transcribed {len(audio_buffer)} bytes in {t1-t0:.3f}s -> '{final_user_text}'")

                            if final_user_text:
                                clean_text = final_user_text.strip().lower()
                                if clean_text in ["thank you.", "thank you", "thanks for watching.", "you", "bye"]:
                                    final_user_text = ""

                            if is_wake_word:
                                if final_user_text:
                                    final_user_text = f"Hey Kion, {final_user_text.strip()}"
                                else:
                                    final_user_text = "Hey Kion"

                            if final_user_text:
                                await safe_send_json({"event": "final_stt", "text": final_user_text}, priority=3)
                            break
                        elif msg_data.get("type") == "append_context":
                            if msg_data.get("text"):
                                interrupted_messages.append({"role": "user", "content": msg_data["text"]})
                    except Exception:
                        pass

        except WebSocketDisconnect:
            print(f"WS Disconnected during STT (session: {session_id})")
            active_sessions.pop(session_id, None)
            return
        except Exception as e:
            print(f"STT Error: {e}")
            active_sessions.pop(session_id, None)
            await websocket.close()
            return

        if not final_user_text and not interrupted_messages:
            try:
                await safe_send_json({"event": "llm_done"}, priority=3)
                await ws_write_queue.join()
            except Exception:
                pass
            active_sessions.pop(session_id, None)
            await websocket.close()
            return

        context = list(history) + interrupted_messages
        if final_user_text:
            context.append({"role": "user", "content": final_user_text})

    # Streaming LLM loop for multi-turn conversational tool calling
    loop = asyncio.get_running_loop()

    try:
        while True:
            sentence_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
            audio_futures: asyncio.Queue[Optional[asyncio.Future]] = asyncio.Queue()

            async def tts_dispatcher():
                while True:
                    sentence = await sentence_queue.get()
                    if sentence is None:
                        await audio_futures.put(None)
                        sentence_queue.task_done()
                        break
                    future = loop.run_in_executor(
                        _tts_pool,
                        generate_pcm_bytes,
                        sentence,
                        "en",
                        session_id,
                        session_voice,
                        session_clone,
                        session_ref_voice
                    )
                    await audio_futures.put(future)
                    sentence_queue.task_done()

            async def audio_sender():
                while True:
                    future = await audio_futures.get()
                    if future is None:
                        audio_futures.task_done()
                        break
                    try:
                        pcm_bytes = await future
                    except Exception as e:
                        print(f"TTS generation error (skipping chunk): {e}")
                        audio_futures.task_done()
                        continue
                    if pcm_bytes and len(pcm_bytes) > 0:
                        b64_audio = base64.b64encode(pcm_bytes).decode('utf-8')
                        await safe_send_json({"event": "tts_audio", "audio": b64_audio}, priority=0)
                    audio_futures.task_done()

            dispatcher_task = asyncio.create_task(tts_dispatcher())
            sender_task = asyncio.create_task(audio_sender())

            async def listen_for_client_events():
                try:
                    while True:
                        data = await websocket.receive()
                        if data.get("type") == "websocket.disconnect":
                            return "disconnect"
                        if data.get("text"):
                            try:
                                msg = json.loads(data["text"])
                                if msg.get("event") == "tool_result":
                                    call_id = msg.get("id") or msg.get("command")
                                    session = active_sessions.get(session_id, {})
                                    futures = session.get("futures", {})
                                    if call_id in futures and not futures[call_id].done():
                                        futures[call_id].set_result(msg.get("result", ""))
                            except Exception:
                                pass
                except Exception:
                    return "disconnect"

            async def run_llm_stream():
                sentence_buffer = ""
                full_turn_text = ""
                try:
                    async for chunk_line in process_request_stream(
                        context,
                        app_tools=app_tools,
                        session_id=session_id
                    ):
                        if not chunk_line.startswith("data: "):
                            continue
                        chunk_str = chunk_line[6:].strip()
                        if not chunk_str:
                            continue
                        event = json.loads(chunk_str)
                        ev_type = event.get("type")

                        if ev_type == "chunk":
                            text_delta = event.get("text", "")
                            if text_delta:
                                full_turn_text += text_delta
                                await safe_send_json({"event": "llm_chunk", "text": text_delta}, priority=2)
                                sentence_buffer += text_delta
                                ready_sentences, sentence_buffer = extract_ready_sentences(sentence_buffer)
                                for s in ready_sentences:
                                    await sentence_queue.put(s)

                        elif ev_type == "tool_call":
                            cleaned_rem = clean_for_tts(sentence_buffer)
                            if cleaned_rem and any(c.isalnum() for c in cleaned_rem):
                                await sentence_queue.put(cleaned_rem)
                            sentence_buffer = ""
                            await sentence_queue.put(None)
                            await dispatcher_task
                            await sender_task

                            tool_cmd = event.get("command", "")
                            tool_params = event.get("parameters", {})
                            tool_id = event.get("id", str(uuid.uuid4()))

                            await safe_send_json({
                                "event": "tool_call",
                                "command": tool_cmd,
                                "parameters": tool_params,
                                "id": tool_id
                            }, priority=1)

                            return {
                                "is_tool": True,
                                "command": tool_cmd,
                                "parameters": tool_params,
                                "id": tool_id,
                                "assistant_text": full_turn_text
                            }

                        elif ev_type == "done":
                            cleaned_rem = clean_for_tts(sentence_buffer)
                            if cleaned_rem and any(c.isalnum() for c in cleaned_rem):
                                await sentence_queue.put(cleaned_rem)
                            sentence_buffer = ""
                            await sentence_queue.put(None)
                            await dispatcher_task
                            await sender_task
                            return {
                                "is_tool": False,
                                "assistant_text": full_turn_text or event.get("text", "")
                            }

                    cleaned_rem = clean_for_tts(sentence_buffer)
                    if cleaned_rem and any(c.isalnum() for c in cleaned_rem):
                        await sentence_queue.put(cleaned_rem)
                    sentence_buffer = ""
                    await sentence_queue.put(None)
                    await dispatcher_task
                    await sender_task
                    return {"is_tool": False, "assistant_text": full_turn_text}

                except Exception as e:
                    print(f"Error in LLM stream: {e}")
                    await sentence_queue.put(None)
                    await dispatcher_task
                    await sender_task
                    return {"error": True}

            llm_task = asyncio.create_task(run_llm_stream())
            listener_task = asyncio.create_task(listen_for_client_events())

            done, pending = await asyncio.wait(
                [llm_task, listener_task],
                return_when=asyncio.FIRST_COMPLETED
            )

            if listener_task in done and listener_task.result() == "disconnect":
                print(f"WS client disconnected during turn (session: {session_id})")
                cancelled_sessions.add(session_id)
                llm_task.cancel()
                for t in pending:
                    t.cancel()
                break

            result = llm_task.result()
            if result.get("error"):
                await safe_send_json({"event": "llm_done"}, priority=3)
                for t in pending:
                    t.cancel()
                break

            if result.get("is_tool"):
                tool_cmd = result["command"]
                tool_id = result["id"]
                tool_fut = loop.create_future()
                active_sessions[session_id]["futures"][tool_id] = tool_fut
                active_sessions[session_id]["futures"][tool_cmd] = tool_fut

                try:
                    tool_result_str = await asyncio.wait_for(tool_fut, timeout=30.0)
                except asyncio.TimeoutError:
                    tool_result_str = "Error: Tool execution timed out on device."

                if result.get("assistant_text"):
                    context.append({"role": "assistant", "content": result["assistant_text"]})
                context.append({"role": "tool", "content": str(tool_result_str), "tool_call_id": tool_id})

                listener_task.cancel()
                continue
            else:
                if result.get("assistant_text"):
                    context.append({"role": "assistant", "content": result["assistant_text"]})
                await safe_send_json({"event": "llm_done"}, priority=3)
                listener_task.cancel()
                break

    finally:
        cancelled_sessions.add(session_id)
        active_sessions.pop(session_id, None)
        try:
            ws_write_counter += 1
            await ws_write_queue.put((999, ws_write_counter, None))
            await ws_writer_task
            await websocket.close()
        except Exception:
            pass
        if len(context) > 1:
            try:
                asyncio.create_task(save_session_memory(session_id, context))
            except Exception as e:
                print(f"Failed committing session memory: {e}")
        print(f"🏁 [WS Closed] Voice session completed: {session_id}")


