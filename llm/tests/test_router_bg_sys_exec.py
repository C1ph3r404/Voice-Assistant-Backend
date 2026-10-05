import time
import json
import unittest
import asyncio
from unittest.mock import patch, MagicMock
from backend.llm.router import (
    dispatch_sys_exec_task,
    get_background_task,
    get_all_background_tasks,
    cancel_background_task,
    process_request,
    BG_TASKS
)

class TestRouterBgSysExec(unittest.TestCase):
    def setUp(self):
        BG_TASKS.clear()

    @patch("backend.llm.router._execute_sys_exec_task")
    def test_dispatch_and_complete_fast(self, mock_exec):
        mock_exec.return_value = "hello from shell"
        task_id, thread = dispatch_sys_exec_task("echo hello", task_id="test_sys_1")
        self.assertEqual(task_id, "test_sys_1")
        thread.join(timeout=2.0)

        task = get_background_task(task_id)
        self.assertIsNotNone(task)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["result"], "hello from shell")

    @patch("backend.llm.router._execute_sys_exec_task")
    def test_cancel_sys_exec_task(self, mock_exec):
        def slow_cmd(cmd, task_info=None):
            time.sleep(2.0)
            return "finished"
        mock_exec.side_effect = slow_cmd
        task_id, thread = dispatch_sys_exec_task("slow_command", task_id="test_sys_2")
        self.assertTrue(cancel_background_task(task_id))
        task = get_background_task(task_id)
        self.assertEqual(task["status"], "cancelled")

    @patch("backend.llm.router._ollama_client.chat")
    @patch("backend.llm.router._execute_sys_exec_task")
    def test_process_request_fast_sys_exec(self, mock_exec, mock_chat):
        mock_exec.return_value = "Linux 6.6.0"

        mock_chat.side_effect = [
            {"message": {"content": '<tool_call>\nsys_exec(command="uname -r")\n</tool_call>'}},
            {"message": {"content": "The kernel version is Linux 6.6.0."}}
        ]

        messages = [{"role": "user", "content": "what is kernel version?"}]
        resp, _ = asyncio.run(process_request(messages, app_tools=[]))

        self.assertEqual(resp.action, "CONVERSATION")
        self.assertIn("Tool Call: sys_exec", resp.text)
        self.assertIn("Tool Result: sys_exec", resp.text)
        self.assertIn("The kernel version is Linux 6.6.0.", resp.text)
        self.assertIsNone(resp.background_task)

    @patch("backend.llm.router._ollama_client.chat")
    @patch("backend.llm.router._execute_sys_exec_task")
    def test_process_request_slow_sys_exec_becomes_background_task(self, mock_exec, mock_chat):
        def slow_cmd(cmd, task_info=None):
            time.sleep(6.0)
            return "Heavy compilation finished"
        mock_exec.side_effect = slow_cmd

        mock_chat.side_effect = [
            {"message": {"content": '<tool_call>\nsys_exec(command="cargo build --release")\n</tool_call>'}},
            {"message": {"content": "[calm=0.3] Build process is running in the background."}}
        ]

        messages = [{"role": "user", "content": "compile the project"}]
        resp, _ = asyncio.run(process_request(messages, app_tools=[]))

        self.assertEqual(resp.action, "CONVERSATION")
        self.assertIn("Background Task: sys_exec", resp.text)
        self.assertIn("Build process is running in the background.", resp.text)
        self.assertIsNotNone(resp.background_task)
        self.assertEqual(resp.background_task["name"], "sys_exec")
        self.assertEqual(resp.background_task["command"], "cargo build --release")
        self.assertEqual(resp.background_task["status"], "running")

if __name__ == "__main__":
    unittest.main()
