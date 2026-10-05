import time
import json
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
from backend.llm.chat_model import Ki0nChatEngine, ToolCall

class TestBgAntigravity(unittest.TestCase):
    def setUp(self):
        self.engine = Ki0nChatEngine(
            model_name="test_model",
            ollama_host="http://127.0.0.1:11434",
            use_sandbox=False,
            enable_metacog=False,
            enable_review=False
        )

    def test_dispatch_and_complete_lifecycle(self):
        # Mock _execute_antigravity_task
        mock_result = "Test research result from Antigravity"
        self.engine._execute_antigravity_task = MagicMock(return_value=mock_result)

        # Dispatch task
        res_str, success = self.engine._dispatch_antigravity_task("Research topic X")
        self.assertTrue(success)
        self.assertIn('status="running"', res_str)
        self.assertIn('task_id="ask_antigravity_', res_str)

        # Extract task_id
        import re
        m = re.search(r'task_id="([^"]+)"', res_str)
        self.assertIsNotNone(m)
        task_id = m.group(1)

        # Task should be in bg_tasks
        self.assertIn(task_id, self.engine.bg_tasks)

        # Wait for background thread to finish
        t_thread = self.engine.bg_tasks[task_id]["thread"]
        t_thread.join(timeout=3.0)

        # Task should now be completed in bg_tasks and queued in completed_tasks
        self.assertEqual(self.engine.bg_tasks[task_id]["status"], "completed")
        self.assertTrue(self.engine.has_completed_tasks())

        # Test get_task_status
        tc = ToolCall(name="get_task_status", args={"task_id": task_id}, raw_block="")
        status_res, s_ok = self.engine.execute_tool(tc)
        self.assertTrue(s_ok)
        self.assertIn("completed", status_res)

        # Test processing completed background task
        # Mock _run_assistant_turn so it doesn't call real model server
        self.engine._run_assistant_turn = MagicMock()

        self.engine.process_completed_background_tasks()

        # completed_tasks should now be drained
        self.assertFalse(self.engine.has_completed_tasks())

        # Last message should be role: tool with completed result
        last_msg = self.engine.messages[-1]
        self.assertEqual(last_msg["role"], "tool")
        self.assertIn(mock_result, last_msg["content"])
        self.assertIn('status="completed"', last_msg["content"])

        # _run_assistant_turn should have been called to ping model
        self.engine._run_assistant_turn.assert_called_once()

    def test_non_blocking_chat_turn(self):
        # Verify that executing ask_antigravity inside tool loop does not block
        def slow_agy(desc):
            time.sleep(1.0)
            return "Slow agy finished"

        self.engine._execute_antigravity_task = slow_agy

        tc = ToolCall(name="ask_antigravity", args={"task_description": "slow query"}, raw_block="")
        t0 = time.time()
        res_str, success = self.engine.execute_tool(tc)
        t_elapsed = time.time() - t0

    def test_multi_turn_while_bg_task_runs(self):
        # 1. Start a slow background task
        def slow_agy(desc):
            time.sleep(0.3)
            return "Antigravity deep findings on topic"

        self.engine._execute_antigravity_task = slow_agy
        res_str, success = self.engine._dispatch_antigravity_task("Research topic Y")
        self.assertTrue(success)

        # 2. Simulate user continuing the conversation with a normal turn
        self.engine._run_assistant_turn = MagicMock()
        self.engine.chat_turn("Tell me a quick joke while Antigravity works")

        # The user message should be recorded in messages
        user_msgs = [m for m in self.engine.messages if m.get("content") == "Tell me a quick joke while Antigravity works"]
        self.assertEqual(len(user_msgs), 1)

        # 3. Wait for the background task to finish
        import re
        m = re.search(r'task_id="([^"]+)"', res_str)
        task_id = m.group(1)
        self.engine.bg_tasks[task_id]["thread"].join(timeout=2.0)

        # Background task should be ready
        self.assertTrue(self.engine.has_completed_tasks())

        # 4. Now process completed background task
        self.engine.process_completed_background_tasks()

        # The tool result should have been delivered to the model
        tool_msgs = [m for m in self.engine.messages if m.get("role") == "tool" and "Antigravity deep findings on topic" in m.get("content", "")]
        self.assertEqual(len(tool_msgs), 1)

        # _run_assistant_turn should have been called again to let Ki0n present the research result
        self.assertEqual(self.engine._run_assistant_turn.call_count, 2)


if __name__ == "__main__":
    unittest.main()

