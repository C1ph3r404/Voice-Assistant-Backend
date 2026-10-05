# KION AI Backend Server

The central backend server for the KION AI Assistant, powering the **Nia** Android app and any standard **OpenAI API** client.

The server operates on the fine-tuned **Ki0n Tiered Tool Architecture**, combining **Tier 1 Hot Tools** (full schemas in prompt), **Tier 2 Cold Tools** (dynamic schema discovery via `load_tool`), and **Metacognitive Epistemic Probing** (RepE activation steering for calibrated confidence).

---

## Architecture Overview

```text
┌──────────────────────────────────────────────────────────────────┐
│                   Clients (Nia App / OpenAI SDK)                 │
└──────────────────┬─────────────────────────────┬─────────────────┘
                   │ /chat                       │ /v1/chat/completions
                   ▼                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                     FastAPI Backend Orchestrator                 │
├──────────────────────────────────────────────────────────────────┤
│ • Epistemic Router (Metacognitive Confidence Probing)            │
│ • Tiered Tool Engine (Hot Schemas + Cold Discovery)              │
│ • Tool Execution & Parsing (<tool_call>func(args)</tool_call>)   │
│ • Kokoro TTS (Optional voice synthesis)                          │
│ • ChromaDB (Semantic memory RAG)                                 │
└──────────────────────────────────┬───────────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────┐
│               Local Model / Ollama (Ki0n_v1:latest)              │
└──────────────────────────────────────────────────────────────────┘
```

---

## Endpoints Documentation

### 1. OpenAI Chat Completions: `POST /v1/chat/completions`
Standard OpenAI-compatible endpoint. Compatible with the official `openai` Python/Node SDKs, LangChain, LiteLLM, or raw HTTP requests.

- **Request Body (JSON)**:
  ```json
  {
    "model": "Ki0n_v1:latest",
    "messages": [
      {"role": "user", "content": "What is 128 divided by 4?"}
    ],
    "stream": false
  }
  ```

- **Response (JSON - Conversational)**:
  ```json
  {
    "id": "chatcmpl-3a9f1b2c4d5e",
    "object": "chat.completion",
    "created": 1727145000,
    "model": "Ki0n_v1:latest",
    "choices": [
      {
        "index": 0,
        "message": {
          "role": "assistant",
          "content": "[calm=0.7] 128 divided by 4 is 32."
        },
        "finish_reason": "stop"
      }
    ],
    "usage": {
      "prompt_tokens": 120,
      "completion_tokens": 15,
      "total_tokens": 135
    },
    "metacognition": {
      "representation_strength": 0.824,
      "epe_projection": 0.450,
      "spectral_entropy": 0.007,
      "is_known": true,
      "steered": false
    }
  }
  ```

- **Response (JSON - Tool Call)**:
  When Ki0n invokes a tool, the **pre-tool acknowledgment** is in `content`, and the tool details are in `tool_calls`:
  ```json
  {
    "id": "chatcmpl-7e8f9a0b1c2d",
    "object": "chat.completion",
    "choices": [
      {
        "index": 0,
        "message": {
          "role": "assistant",
          "content": "Checking status.",
          "tool_calls": [
            {
              "id": "call_12345678",
              "type": "function",
              "function": {
                "name": "sys_exec",
                "arguments": "{\"command\": \"uptime\"}"
              }
            }
          ]
        },
        "finish_reason": "tool_calls"
      }
    ]
  }
  ```

- **Streaming (`stream: true`)**:
  Returns Server-Sent Events (`text/event-stream`):
  ```text
  data: {"id":"chatcmpl-123","object":"chat.completion.chunk","choices":[{"delta":{"content":"Checking"}}]}
  ...
  data: [DONE]
  ```

---

### 2. OpenAI Models Catalog: `GET /v1/models`
Returns list of available models installed in Ollama.

- **Response (JSON)**:
  ```json
  {
    "object": "list",
    "data": [
      {"id": "Ki0n_v1:latest", "object": "model", "owned_by": "kion"}
    ]
  }
  ```

---

### 3. Nia App Direct Chat: `POST /chat`
Endpoint used by the **Nia** Android application.

- **Request Body (JSON)**:
  ```json
  {
    "text": "Turn on the flashlight",
    "history": [
      {"role": "user", "content": "Hi"}
    ],
    "think_mode": true
  }
  ```

- **Response (JSON - Tool Call)**:
  ```json
  {
    "text": "Turning on flashlight.",
    "action": "TOOL_CALL",
    "command": "toggle_flashlight",
    "parameters": {
      "state": "on"
    },
    "id": "call_98765",
    "audio_url": null,
    "metacognition": {
      "representation_strength": 0.81,
      "is_known": true,
      "steered": false
    }
  }
  ```

- **Response (JSON - Conversational)**:
  ```json
  {
    "text": "[playful=0.6] Flashlight is on!",
    "action": "CONVERSATION",
    "command": null,
    "parameters": null,
    "audio_url": "http://127.0.0.1:8000/audio/some_uuid.mp3"
  }
  ```

---

### 4. Sandbox Command Execution: `POST /sandbox`
Executes bash commands in the isolated Linux user sandbox.

- **Request**: `{"command": "echo Hello from Sandbox"}`
- **Response**: `{"result": "Hello from Sandbox"}`

---

### 5. Memory Search: `POST /memory/search`
Queries past conversational memories via ChromaDB.

- **Request**: `{"query": "Where did we leave off with the Docker setup?", "limit": 3}`
- **Response**: `{"results": [...]}`

---

### 6. Delete Memory Session: `DELETE /memory/session/{session_id}`
Deletes conversation memory for a given session ID.

- **Response**: `{"success": true}`

---

## Starting the Server

Start via the runner script:
```bash
/home/nate/AI/backend/start_server.sh
```

Or using `uv` directly:
```bash
uv run uvicorn backend.api.main:app --host 0.0.0.0 --port 8000
```
