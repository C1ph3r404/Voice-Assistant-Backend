import time
import json
import unittest
from unittest.mock import patch, MagicMock
from backend.llm.router import (
    dispatch_antigravity_task,
    get_background_task,
    get_all_background_tasks,
    cancel_background_task,
    BG_TASKS
)

class TestRouterBgAntigravity(unittest.TestCase):
    def setUp(self):
        BG_TASKS.clear()

    @patch("backend.llm.router._execute_antigravity_task")
    def test_dispatch_and_complete(self, mock_exec):
        mock_exec.return_value = "Detailed research findings"
        task_id, thread = dispatch_antigravity_task("Research metacognition", task_id="test_task_1")
        self.assertEqual(task_id, "test_task_1")
        thread.join(timeout=2.0)

        task = get_background_task(task_id)
        self.assertIsNotNone(task)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["result"], "Detailed research findings")

    @patch("backend.llm.router._execute_antigravity_task")
    def test_cancel_task(self, mock_exec):
        def slow_task(desc):
            time.sleep(2.0)
            return "Slow result"
        mock_exec.side_effect = slow_task
        task_id, thread = dispatch_antigravity_task("Slow task", task_id="test_task_2")
        self.assertTrue(cancel_background_task(task_id))
        task = get_background_task(task_id)
        self.assertEqual(task["status"], "cancelled")

    def test_list_all_tasks(self):
        BG_TASKS["t1"] = {"task_id": "t1", "name": "ask_antigravity", "command": "cmd1", "status": "running", "duration": 1.0, "result": None}
        tasks = get_all_background_tasks()
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["id"], "t1")

    @patch("backend.llm.router._ollama_client.chat")
    @patch("backend.llm.router._execute_antigravity_task")
    def test_process_request_slow_ask_antigravity(self, mock_exec, mock_chat):
        import asyncio
        from backend.llm.router import process_request

        def slow_agy(desc):
            time.sleep(6.0)
            return "Eventual output"
        mock_exec.side_effect = slow_agy

        # Mock first turn to output tool call, second turn to output ack
        mock_chat.side_effect = [
            {"message": {"content": "<tool_call>\nask_antigravity(task_description=\"deep research\")\n</tool_call>"}},
            {"message": {"content": "[calm=0.3] Handed the research query off to Antigravity in the background."}}
        ]

        messages = [{"role": "user", "content": "research something deep"}]
        resp, _ = asyncio.run(process_request(messages, app_tools=[]))

        self.assertEqual(resp.action, "CONVERSATION")
        self.assertIn("Background Task: ask_antigravity", resp.text)
        self.assertIn("Handed the research query off to Antigravity", resp.text)
        self.assertIsNotNone(resp.background_task)
        self.assertEqual(resp.background_task["name"], "ask_antigravity")
        self.assertEqual(resp.background_task["status"], "running")

if __name__ == "__main__":
    unittest.main()

