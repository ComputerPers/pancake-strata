"""STRATA_TUNE (serve/tune.py, off by default).  No GPU, no model."""
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server, tune
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

# a fake `strata --serve`: writes every line it gets to a file; TUNE is answered as the engine answers it
FAKE = r'''import sys
log = sys.argv[sys.argv.index('--log') + 1]
print('READY 4096 stop', flush=True)
for raw in sys.stdin:
    line = raw.rstrip('\n')
    if line == 'QUIT':
        break
    with open(log, 'a') as f:
        f.write(line + '\n')
    if line.startswith('TUNE '):
        if 'spec_min_p=2' in line:
            print('ERR TUNE: spec_min_p must be 0 to 1, or start', flush=True)
        else:
            print('TUNED ' + line[5:].replace('=start', '=6'), flush=True)
'''


def user(text):
    return {"role": "user", "content": text}


class Switch(unittest.TestCase):
    def setUp(self):
        self.addCleanup(tune.configure, {}, lambda m: None)

    def test_off_by_default(self):
        said = []
        for env in ({}, {"STRATA_TUNE": "0"}, {"STRATA_TUNE": "yes"}):
            self.assertFalse(tune.configure(env, say=said.append))
        self.assertEqual(said, [])

    def test_start_line(self):
        said = []
        self.assertTrue(tune.configure({"STRATA_TUNE": "1"}, say=said.append))
        self.assertEqual(len(said), 1)
        self.assertIn("STRATA_TUNE=1", said[0])


class Line(unittest.TestCase):
    def test_listed_names_and_numbers_only(self):
        self.assertEqual(tune.tune_line({"prompt_cache": 0, "spec_min_p": 0.4, "short_read": "start"}),
                         "TUNE prompt_cache=0 spec_min_p=0.4 short_read=start")
        bad = [None, {}, [], {"max_context": 9}, {"prefill_chunk": 1}, {"prompt_cache\nQUIT": 1}, {"prompt_cache": "0"},
               {"prompt_cache": "0\nQUIT"}, {"prompt_cache": True}, {"prompt_cache": None}, {"prompt_cache": [1]},
               {"spec_min_p": float("nan")}, {"spec_min_p": float("inf")}, {"short_read": 10 ** 40}]
        for settings in bad:
            with self.assertRaises(ValueError, msg=repr(settings)):
                tune.tune_line(settings)

    def test_parse_tuned(self):
        self.assertEqual(tune.parse_tuned("TUNED prompt_cache=0 spec_min_p=0.4 junk other=1"),
                         {"prompt_cache": 0, "spec_min_p": 0.4})


class EngineLine(unittest.TestCase):
    def test_the_line_and_the_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            script, log = Path(tmp) / "engine.py", Path(tmp) / "got.txt"
            script.write_text(FAKE, encoding="utf-8")
            real = server.subprocess.Popen
            with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                eng = server.StrataEngine("strata", ["--log", str(log)])
            try:
                self.assertEqual(eng.tune({"prompt_cache": 0}), {"prompt_cache": 0})
                self.assertEqual(eng.tune({"prompt_cache": "start"}), {"prompt_cache": 6})
                with self.assertRaisesRegex(ValueError, "0 to 1"):
                    eng.tune({"spec_min_p": 2})
                with self.assertRaisesRegex(ValueError, "unknown name"):
                    eng.tune({"kv": 1})
                eng.hy4_engine = True
                with self.assertRaisesRegex(ValueError, "cannot change"):
                    eng.tune({"prompt_cache": 0})
            finally:
                eng.close()
            self.assertEqual(log.read_text().splitlines()[:3], ["TUNE prompt_cache=0", "TUNE prompt_cache=start", "TUNE spec_min_p=2"])


class Http(unittest.TestCase):
    def setUp(self):
        self.addCleanup(tune.configure, {}, lambda m: None)

    def start(self, api_key="", **env):
        tune.configure(env, say=lambda m: None)
        tok = ByteTokenizer()
        engine = MockEngine(tok, "hello", max_context=4096)
        self.calls = []

        def change(settings):
            self.calls.append(dict(settings))
            return dict(settings)

        engine.tune = change
        svc = Service(engine, tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        svc.api_key = api_key
        httpd = serve(svc, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        return httpd

    def post(self, httpd, path, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=20)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **(headers or {})})
            r = conn.getresponse()
            return r.status, r.read().decode()
        finally:
            conn.close()

    def test_no_endpoint_without_the_switch(self):
        status, body = self.post(self.start(), "/v1/tune", {"settings": {"prompt_cache": 0}})
        self.assertEqual(status, 404)
        self.assertEqual(self.calls, [])

    def test_the_endpoint(self):
        httpd = self.start(STRATA_TUNE="1")
        status, body = self.post(httpd, "/v1/tune", {"settings": {"prompt_cache": 0}})
        self.assertEqual((status, json.loads(body)), (200, {"status": "ok", "applied": {"prompt_cache": 0}}))
        for bad in ({}, {"settings": {"max_context": 1}}, {"settings": {"prompt_cache": "1"}}):
            self.assertEqual(self.post(httpd, "/v1/tune", bad)[0], 400, bad)
        self.assertEqual(self.calls, [{"prompt_cache": 0}])

    def test_the_api_key_rule(self):
        httpd = self.start(api_key="k-1234567890", STRATA_TUNE="1")
        body = {"settings": {"prompt_cache": 0}}
        self.assertEqual(self.post(httpd, "/v1/tune", body)[0], 401)
        self.assertEqual(self.post(httpd, "/v1/tune", body, {"Authorization": "Bearer wrong"})[0], 401)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.post(httpd, "/v1/tune", body, {"Authorization": "Bearer k-1234567890"})[0], 200)

    def test_a_foreign_page_is_refused(self):
        httpd = self.start(STRATA_TUNE="1")
        status, _ = self.post(httpd, "/v1/tune", {"settings": {"prompt_cache": 0}}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(status, 403)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
