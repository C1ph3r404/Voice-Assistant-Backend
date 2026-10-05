import unittest
import asyncio
from unittest.mock import patch, MagicMock

from backend.llm.router import (
    prepare_llm_messages,
    execute_server_tool,
    process_request,
    HOT_TIER_APP_TOOLS,
    DEFAULT_APP_HOT_TOOLS,
    DEFAULT_APP_COLD_REGISTRY,
    APP_TOOL_DEFINITIONS,
    BASELINE_HOT_TOOLS,
    BASELINE_COLD_REGISTRY
)


class TestTieredTools(unittest.TestCase):

    def test_default_tool_tiers(self):
        """Verifies that open_app, set_alarm, make_phone_call are hot, and others are cold by default."""
        messages = [{"role": "user", "content": "hello"}]
        _, hot_tools, cold_tools = prepare_llm_messages(messages, app_tools=None)

        hot_names = {t["name"] for t in hot_tools}
        cold_names = set(cold_tools.keys())

        # Hot tier tools
        self.assertIn("open_app", hot_names)
        self.assertIn("set_alarm", hot_names)
        self.assertIn("make_phone_call", hot_names)
        self.assertIn("load_tool", hot_names)
        self.assertIn("sys_exec", hot_names)
        self.assertIn("ask_antigravity", hot_names)

        # Cold tier tools
        expected_cold = {
            "spotify_control",
            "capture_camera_image",
            "take_screenshot",
            "read_screen_text",
            "toggle_flashlight",
            "read_file",
            "write_file",
            "web_fetch"
        }
        for name in expected_cold:
            self.assertIn(name, cold_names)
            self.assertNotIn(name, hot_names, f"{name} should NOT be in hot tools")

        # Ensure hot app tools are not in cold tools
        for name in HOT_TIER_APP_TOOLS:
            self.assertNotIn(name, cold_names, f"{name} should NOT be in cold tools")

    def test_dynamic_incoming_app_tools(self):
        """Verifies that app_tools sent from the mobile client are correctly categorized into hot vs cold."""
        incoming_tools = [
            {
                "name": "spotify_control",
                "description": "Custom spotify controller",
                "parameters": {"action": {"type": "string"}, "query": {"type": "string"}}
            },
            {
                "name": "make_phone_call",
                "description": "Custom dialer",
                "parameters": {"contact_name": {"type": "string"}}
            },
            {
                "name": "open_app",
                "description": "Custom launcher",
                "parameters": {"app_name": {"type": "string"}}
            },
            {
                "name": "set_alarm",
                "description": "Custom alarm setter",
                "parameters": {"hour": {"type": "integer"}, "minute": {"type": "integer"}}
            },
            {
                "name": "capture_camera_image",
                "description": "Custom camera tool",
                "parameters": {"camera": {"type": "string"}}
            },
            {
                "name": "take_screenshot",
                "description": "Custom screenshot tool",
                "parameters": {}
            },
            {
                "name": "read_screen_text",
                "description": "Custom OCR tool",
                "parameters": {}
            },
            {
                "name": "toggle_flashlight",
                "description": "Custom torch tool",
                "parameters": {"state": {"type": "string"}}
            }
        ]

        messages = [{"role": "user", "content": "play music"}]
        _, hot_tools, cold_tools = prepare_llm_messages(messages, app_tools=incoming_tools)

        hot_names = {t["name"] for t in hot_tools}
        cold_names = set(cold_tools.keys())

        # Exact hot tools from app
        self.assertIn("open_app", hot_names)
        self.assertIn("set_alarm", hot_names)
        self.assertIn("make_phone_call", hot_names)

        # Remaining app tools must be in cold tier
        remaining_cold = [
            "spotify_control",
            "capture_camera_image",
            "take_screenshot",
            "read_screen_text",
            "toggle_flashlight"
        ]
        for name in remaining_cold:
            self.assertIn(name, cold_names)
            self.assertNotIn(name, hot_names)

        # Check description override for hot tool
        open_app_tool = next(t for t in hot_tools if t["name"] == "open_app")
        self.assertEqual(open_app_tool["description"], "Custom launcher")

        # Check description override for cold tool
        self.assertEqual(cold_tools["spotify_control"]["description"], "Custom spotify controller")

    def test_load_tool_schema_formatting(self):
        """Verifies load_tool correctly formats schemas for cold tools, including empty parameters."""
        _, _, cold_tools = prepare_llm_messages([{"role": "user", "content": "hi"}], app_tools=None)

        # 1. Spotify control schema loading
        res, success = execute_server_tool("load_tool", {"name": "spotify_control"}, cold_tools)
        self.assertTrue(success)
        self.assertIn("Tool 'spotify_control' loaded.", res)
        self.assertIn("- action (string, required):", res)
        self.assertIn("Call this function now.", res)

        # 2. Parameter-less cold tool (take_screenshot)
        res_shot, success_shot = execute_server_tool("load_tool", {"name": "take_screenshot"}, cold_tools)
        self.assertTrue(success_shot)
        self.assertIn("Tool 'take_screenshot' loaded.", res_shot)
        self.assertIn("(No parameters required)", res_shot)

        # 3. Parameter-less cold tool (read_screen_text)
        res_ocr, success_ocr = execute_server_tool("load_tool", {"name": "read_screen_text"}, cold_tools)
        self.assertTrue(success_ocr)
        self.assertIn("Tool 'read_screen_text' loaded.", res_ocr)
        self.assertIn("(No parameters required)", res_ocr)

        # 4. Unknown tool
        res_err, success_err = execute_server_tool("load_tool", {"name": "unknown_tool"}, cold_tools)
        self.assertFalse(success_err)
        self.assertIn("Error: Tool 'unknown_tool' not found", res_err)

    @patch("backend.llm.router._ollama_client.chat")
    def test_hot_tool_direct_invocation(self, mock_chat):
        """Verifies that hot tier tools (e.g. open_app, set_alarm, make_phone_call) are called directly without load_tool."""
        mock_chat.return_value = {
            "message": {
                "content": '<tool_call>\nopen_app(app_name="Spotify")\n</tool_call>'
            }
        }
        messages = [{"role": "user", "content": "Open Spotify"}]
        resp, _ = asyncio.run(process_request(messages, app_tools=None))

        self.assertEqual(resp.action, "TOOL_CALL")
        self.assertEqual(resp.command, "open_app")
        self.assertEqual(resp.parameters, {"app_name": "Spotify"})

    @patch("backend.llm.router._ollama_client.chat")
    def test_cold_tool_two_step_invocation(self, mock_chat):
        """Verifies that cold tier tools (e.g. toggle_flashlight) go through load_tool first, then invoke."""
        # Turn 1: LLM calls load_tool(name="toggle_flashlight")
        # Turn 2: LLM calls toggle_flashlight(state="on")
        mock_chat.side_effect = [
            {
                "message": {
                    "content": '<tool_call>\nload_tool(name="toggle_flashlight")\n</tool_call>'
                }
            },
            {
                "message": {
                    "content": '<tool_call>\ntoggle_flashlight(state="on")\n</tool_call>'
                }
            }
        ]

        messages = [{"role": "user", "content": "Turn on the flashlight"}]
        resp, _ = asyncio.run(process_request(messages, app_tools=None))

        self.assertEqual(resp.action, "TOOL_CALL")
        self.assertEqual(resp.command, "toggle_flashlight")
        self.assertEqual(resp.parameters, {"state": "on"})


if __name__ == "__main__":
    unittest.main()
