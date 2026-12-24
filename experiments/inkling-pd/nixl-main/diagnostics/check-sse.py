import json
import asyncio
import httpx
from runpy import run_path

data_lines = run_path("examples/inkling_pd/proxy.py")["_data_lines"]


class Fragment(httpx.AsyncByteStream):
    def __init__(self, a):
        self.a = a

    async def __aiter__(self):
        for x in self.a:
            yield x


async def main():
    n = 0
    for sep in ["\u2028", "\u2029", "\u0085"]:
        for eol in ["\n", "\r\n"]:
            raw = "data: " + json.dumps(
                dict(text="x" + sep + "你好", token_ids=[7]), ensure_ascii=False
            )
            wire = (raw + eol * 2 + "data: [DONE]" + eol * 2).encode()
            previous = [
                x async for x in httpx.Response(200, content=wire).aiter_lines()
            ]
            try:
                json.loads(previous[0][6:])
            except json.JSONDecodeError:
                pass
            else:
                raise AssertionError(previous)
            for i in range(len(wire) + 1):
                new = [
                    x
                    async for x in data_lines(
                        httpx.Response(200, stream=Fragment([wire[:i], wire[i:]]))
                    )
                ]
                assert new == [raw, "", "data: [DONE]", ""], (i, new)
                n += 1
    print(
        "RED under httpx.aiter_lines for all 6 inputs, PASS corrected split cases:", n
    )


asyncio.run(main())
