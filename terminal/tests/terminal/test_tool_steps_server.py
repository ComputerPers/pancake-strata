"""STRATA_TOOL_STEP_SPLIT through the server's reply loop: the ids a client receives carry the response's mark.  Mock engine."""
from __future__ import annotations

import json
import re
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERMINAL))
from serve import tool_steps  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

CALLS = ("</think>\n\n<tool_call>\n<function=search>\n<parameter=q>\na\n</parameter>\n</function>\n</tool_call>\n"
         "<tool_call>\n<function=search>\n<parameter=q>\nb\n</parameter>\n</function>\n</tool_call>")
TOOLS = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object",
                                                                          "properties": {"q": {"type": "string"}}}}}]


class Ids(unittest.TestCase):
    def ask(self, on: bool) -> list[str]:
        tok = ByteTokenizer()
        with mock.patch.object(tool_steps, "ON", on):
            svc = Service(MockEngine(tok, [CALLS]), tok, ChatTemplate(TERMINAL / "serve" / "chat_template.jinja"), model_name="m")
            httpd = serve(svc, host="127.0.0.1", port=0)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": TOOLS}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    reply = json.load(r)
            finally:
                httpd.shutdown()
                httpd.server_close()
        return [c["id"] for c in reply["choices"][0]["message"]["tool_calls"]]

    def test_ids_are_marked_only_with_the_switch(self):
        marked = [re.fullmatch(r"call_([0-9a-f]{16})_(\d)", i) for i in self.ask(True)]
        self.assertEqual([m.group(2) for m in marked], ["0", "1"])
        self.assertEqual(marked[0].group(1), marked[1].group(1))
        self.assertTrue(all(re.fullmatch(r"call_[0-9a-f]{24}", i) for i in self.ask(False)))


if __name__ == "__main__":
    unittest.main()
