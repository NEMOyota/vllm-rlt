"""CPU-only loopback fixture for the native Round 0 client and process supervisor."""

import asyncio
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

from experiments.glm54_ascend.worker_probe import snapshot_middleware

MODEL = sys.argv[sys.argv.index("--served-model-name") + 1]
MODE = os.environ["STUB_MODE"]


class Handler(BaseHTTPRequestHandler):
    completions = 0

    def respond(self, payload, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    async def collective_rpc(self, method, timeout):
        assert Handler.completions == 6 and method == "glm54_snapshot" and timeout > 0
        run = Path(os.environ["GLM54_ROUND0_RUN"])
        (run / "stub-rpc").touch(exist_ok=False)
        if MODE == "rpc-timeout":
            raise TimeoutError("private-detail")
        if MODE == "duplicate":
            return [1, *range(1, 8)]
        if MODE == "no-zero":
            for rank in range(1, 8):
                (run / f"rank-{rank}.json").write_text(json.dumps({"rank": rank}))
        return list(reversed(range(8)))

    def do_GET(self):
        if self.path == "/health":
            self.respond({})
        elif self.path == "/v1/models":
            assert self.headers["Authorization"] == "Bearer " + os.environ["VLLM_API_KEY"]
            if "--middleware" in sys.argv and MODE != "no-middleware":
                request = NS(
                    method="GET", url=NS(path=self.path), app=NS(state=NS(engine_client=self))
                )

                async def success(request):
                    return NS(status_code=200)

                asyncio.run(snapshot_middleware(request, success))
            self.respond({"data": [{"id": MODEL if MODE != "wrong-model" else "another"}]})
        else:
            self.respond({}, 404)

    def do_POST(self):
        assert self.headers["Authorization"] == "Bearer " + os.environ["VLLM_API_KEY"]
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["model"] == MODEL
        if self.path == "/tokenize":
            self.respond({"tokens": [1, 2, 3]})
            return
        assert self.path == "/v1/completions"
        assert request["prompt"] == [1, 2, 3] and request["temperature"] == 0
        assert request["return_token_ids"] and request["logprobs"] == 1
        Handler.completions += 1
        if MODE == "http-error":
            self.respond({"error": "private-body"}, 500)
            return
        repeated = Handler.completions > 1
        choice = {
            "prompt_token_ids": [1, 2, 3] if MODE != "wrong-prompt" else [9, 9, 9],
            "token_ids": [4, 6 if MODE == "drift" and repeated else 5],
            "text": "" if MODE == "empty" else "private-completion",
            "finish_reason": "stop",
            "logprobs": {"token_logprobs": [2.5 if repeated else 2, 1.0]},
        }
        self.respond(
            {
                "model": MODEL,
                "choices": [choice],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }
        )


if __name__ == "__main__":
    assert sys.argv[1] == "serve"
    assert "rlt" not in os.environ["VLLM_PLUGINS"]
    assert os.environ["VLLM_SERVER_DEV_MODE"] == "0"
    assert ("--worker-extension-cls" in sys.argv) == ("--middleware" in sys.argv)
    if "--middleware" in sys.argv:
        assert sys.argv[sys.argv.index("--middleware") + 1].endswith(
            ".worker_probe.snapshot_middleware"
        )
    assert sys.argv[sys.argv.index("--host") + 1] == "127.0.0.1"
    assert sys.argv[sys.argv.index("--tensor-parallel-size") + 1] == "8"
    assert "--enable-expert-parallel" in sys.argv and "--enforce-eager" in sys.argv
    if MODE == "exit":
        print('[rank3] File "/home/private/vllm_ascend/models/glm54/model.py", line 32, in run')
        print("[rank3] RuntimeError: private-error 10.8.0.2")
        sys.exit(17)
    if MODE == "slow":
        time.sleep(30)
    with HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler) as server:
        server.serve_forever()
