import os
import sys
import json
import base64
import numpy as np
from pathlib import Path

# Add backend to sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from fastapi.testclient import TestClient
from backend.api.main import app

client = TestClient(app)

def test_voice_settings():
    print("\n--- 1. Testing /voice/settings ---")
    res = client.get("/voice/settings")
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    data = res.json()
    print("Available voices settings:", data)
    assert "native_voices" in data
    assert "cloned_voices" in data
    assert "af_heart" in data["native_voices"]
    print("Voice settings GET passed!")

    # Test updating settings
    update_res = client.post("/voice/settings", json={"use_kokoclone": False, "voice": "af_bella"})
    assert update_res.status_code == 200
    updated_data = update_res.json()
    assert updated_data["default_native_voice"] == "af_bella"
    print("Voice settings POST passed!")

def test_voice_chat_prefill():
    print("\n--- 2. Testing /ws/voice_chat with Prefill (Instant Voice Turn) ---")
    with client.websocket_connect("/ws/voice_chat") as ws:
        init_msg = {
            "history": [],
            "tools": [],
            "prefill": {"role": "user", "content": "Say hello in three words."},
            "use_kokoclone": False
        }
        ws.send_text(json.dumps(init_msg))

        received_chunks = []
        received_audio_chunks = []
        is_done = False

        while not is_done:
            msg = ws.receive_text()
            data = json.loads(msg)
            event = data.get("event")
            if event == "llm_chunk":
                received_chunks.append(data.get("text", ""))
            elif event == "tts_audio":
                b64 = data.get("audio", "")
                raw_pcm = base64.b64decode(b64)
                assert len(raw_pcm) > 0
                received_audio_chunks.append(raw_pcm)
                print(f"  [TTS chunk received]: {len(raw_pcm)} bytes PCM")
            elif event == "llm_done":
                is_done = True
                print("  [Session completed]: llm_done received!")

        full_text = "".join(received_chunks)
        print(f"Full assistant response: '{full_text}'")
        assert len(received_audio_chunks) > 0, "Expected at least one TTS audio chunk!"
        print("Prefill voice session test passed!")

def test_voice_chat_tool_call_flow():
    print("\n--- 3. Testing /ws/voice_chat Client Tool Call & Resumption ---")
    with client.websocket_connect("/ws/voice_chat") as ws:
        init_msg = {
            "history": [],
            "tools": [
                {
                    "name": "set_alarm",
                    "description": "Sets an alarm on the phone",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "time": {"type": "string"},
                            "label": {"type": "string"}
                        },
                        "required": ["time"]
                    }
                }
            ],
            "prefill": {"role": "user", "content": "Set an alarm for 7 AM."},
            "use_kokoclone": False
        }
        ws.send_text(json.dumps(init_msg))

        tool_called = False
        tool_call_id = None
        is_done = False
        post_tool_audio_chunks = []

        while not is_done:
            msg = ws.receive_text()
            data = json.loads(msg)
            event = data.get("event")
            if event == "tool_call":
                tool_called = True
                tool_call_id = data.get("id")
                cmd = data.get("command")
                print(f"  [Device Tool Triggered]: command={cmd}, id={tool_call_id}, params={data.get('parameters')}")
                assert cmd == "set_alarm"

                # Simulate Android device executing tool and sending tool_result back
                tool_result_msg = {
                    "event": "tool_result",
                    "id": tool_call_id,
                    "result": json.dumps({"status": "success", "message": "Alarm set for 7:00 AM"})
                }
                ws.send_text(json.dumps(tool_result_msg))
                print("  [Client -> Server]: Sent tool_result back!")


            elif event == "tts_audio":
                raw_pcm = base64.b64decode(data.get("audio", ""))
                post_tool_audio_chunks.append(raw_pcm)

            elif event == "llm_done":
                is_done = True
                print("  [Session completed]: llm_done received after tool completion!")

        assert tool_called, "Expected tool_call event to be emitted by model!"
        print("Tool call and resumption test passed!")

def test_voice_chat_kokoclone():
    print("\n--- 4. Testing /ws/voice_chat with KokoClone Voice Conversion ---")
    with client.websocket_connect("/ws/voice_chat") as ws:
        init_msg = {
            "history": [],
            "tools": [],
            "prefill": {"role": "user", "content": "Hi! Voice clone test."},
            "use_kokoclone": True,
            "clone_voice": "E-girl.mp3"
        }
        ws.send_text(json.dumps(init_msg))

        received_audio_chunks = []
        is_done = False

        while not is_done:
            msg = ws.receive_text()
            data = json.loads(msg)
            event = data.get("event")
            if event == "tts_audio":
                raw_pcm = base64.b64decode(data.get("audio", ""))
                received_audio_chunks.append(raw_pcm)
                print(f"  [KokoClone Cloned Audio]: {len(raw_pcm)} bytes PCM")
            elif event == "llm_done":
                is_done = True

        assert len(received_audio_chunks) > 0, "Expected at least one KokoClone audio chunk!"
        print("KokoClone voice conversion test passed!")

def test_voice_chat_moonshine_client_stt():
    print("\n--- 5. Testing /ws/voice_chat with Moonshine (Client-Side App STT) ---")
    with client.websocket_connect("/ws/voice_chat") as ws:
        init_msg = {
            "history": [],
            "tools": [],
            "use_kokoclone": False
        }
        ws.send_text(json.dumps(init_msg))

        # Moonshine on the Android app transcribes on-device and sends append_context + stop
        ws.send_text(json.dumps({"type": "append_context", "text": "What is two plus two?"}))
        ws.send_text(json.dumps({"text": "stop"}))

        received_chunks = []
        received_audio = []
        is_done = False

        while not is_done:
            msg = ws.receive_text()
            data = json.loads(msg)
            event = data.get("event")
            if event == "llm_chunk":
                received_chunks.append(data.get("text", ""))
            elif event == "tts_audio":
                received_audio.append(base64.b64decode(data.get("audio", "")))
            elif event == "llm_done":
                is_done = True

        full_reply = "".join(received_chunks)
        print(f"Assistant replied to Moonshine transcription: '{full_reply}'")
        assert len(received_audio) > 0
        assert "4" in full_reply or "four" in full_reply.lower()
        print("Moonshine client-side STT test passed!")

if __name__ == "__main__":
    test_voice_settings()
    test_voice_chat_prefill()
    test_voice_chat_tool_call_flow()
    # test_voice_chat_kokoclone()  # 1-shot voice cloning commented out (heavy)
    test_voice_chat_moonshine_client_stt()
    print("\n ALL LIVE VOICE CONVERSATION TESTS PASSED SUCCESSFULLY!")


