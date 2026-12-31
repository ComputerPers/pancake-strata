"""STRATA_TCP_NODELAY (serve/server.py, off by default).  No GPU, no model."""
import json
import socket
import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve


class NoDelay(unittest.TestCase):
    def ask(self, nodelay):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello there", max_context=4096), tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        if nodelay is not None:
            svc.tcp_nodelay = nodelay
        httpd = serve(svc, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        seen = []
        real = socket.socket.setsockopt

        def spy(sock, level, option, *rest):
            seen.append((level, option))
            return real(sock, level, option, *rest)

        data = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        with mock.patch.object(socket.socket, "setsockopt", spy):
            # a plain socket: http.client sets TCP_NODELAY on its own side, which the spy would count
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=20) as sock:
                sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                             b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(data) + data)
                raw = b""
                while piece := sock.recv(65536):
                    raw += piece
        head, _, body = raw.partition(b"\r\n\r\n")
        self.assertIn(b" 200 ", head.split(b"\r\n")[0])
        answer = json.loads(body)["choices"][0]["message"]
        return httpd.RequestHandlerClass.disable_nagle_algorithm, (socket.IPPROTO_TCP, socket.TCP_NODELAY) in seen, answer

    def test_off_is_the_socketserver_default_and_on_sets_the_option(self):
        off_flag, off_set, off_answer = self.ask(None)
        on_flag, on_set, on_answer = self.ask(True)
        self.assertEqual((off_flag, off_set), (False, False))
        self.assertEqual((on_flag, on_set), (True, True))
        self.assertEqual(on_answer, off_answer)


if __name__ == "__main__":
    unittest.main()
