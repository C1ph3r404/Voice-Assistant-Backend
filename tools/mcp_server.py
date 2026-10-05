import sys
import json
import os
import urllib.request
import urllib.parse
from uuid import uuid4

SESSION_ID = os.environ.get("KION_SESSION_ID", "default")
TOOLS_FILE = f"/tmp/kion_tools_{SESSION_ID}.json"

def log(msg):
    sys.stderr.write(str(msg) + "\n")
    sys.stderr.flush()

def main():
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
            
        if "id" not in req:
            # Notification, ignore (e.g. notifications/initialized)
            if req.get("method") == "notifications/initialized":
                pass
            continue
            
        method = req.get("method")
        req_id = req["id"]
        
        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "kion-mcp-server",
                        "version": "1.0.0"
                    }
                }
            }
        elif method == "tools/list":
            tools = []
            try:
                if os.path.exists(TOOLS_FILE):
                    with open(TOOLS_FILE, "r") as f:
                        app_tools = json.load(f)
                        for t in app_tools:
                            # agy natively handles laptop actions and its own delegation, so skip these
                            if t["name"] in ["laptop_action", "ask_antigravity"]:
                                continue
                            tools.append({
                                "name": t["name"],
                                "description": t.get("description", ""),
                                "inputSchema": t.get("parameters", {})
                            })
            except Exception as e:
                log(f"Error reading tools: {e}")
                
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": tools
                }
            }
        elif method == "tools/call":
            params = req.get("params", {})
            name = params.get("name")
            args = params.get("arguments", {})
            
            try:
                url = "http://127.0.0.1:8000/internal/mcp_tool_call"
                data = json.dumps({
                    "session_id": SESSION_ID,
                    "name": name,
                    "arguments": args
                }).encode('utf-8')
                
                req_obj = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(req_obj, timeout=60.0) as response:
                    res_body = response.read().decode('utf-8')
                    res_data = json.loads(res_body)
                    result_text = res_data.get("result", "Success")
                content = [{"type": "text", "text": result_text}]
            except Exception as e:
                log(f"Error calling internal tool API: {e}")
                content = [{"type": "text", "text": f"Error calling tool: {e}", "isError": True}]
                
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": content
                }
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": f"Method not found: {method}"
                }
            }
            
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
