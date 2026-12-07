import http.server
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import numpy as np
from analysis import performance
from performance import requests_for, window
from plan import KIT, SPARSE, matrix, service_args, write
from runner import options, estimate
from validate import guards, paths, compare_files, complete_state


class Suite(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_counts_and_balancing(self):
        from budget import windows

        for p, n, t, s, w in (
            ("core", 72, 172552, 457.87, 198.69),
            ("full", 216, 316936, 927.86, 366.75),
        ):
            for flags in ([], ["--shared-sparse"]):
                plan = matrix(options(["--profile", p, *flags]))
                perf = [
                    j
                    for j in plan
                    if j["gate"] == "performance" and j["role"] != "production-check"
                ]
                self.assertEqual(len(perf), 6 if flags else 8)
                cells = [
                    (j["budget"], m, w, r)
                    for j in perf
                    for m, w, r in windows(j)
                    if r >= 0
                ]
                self.assertEqual(len(cells), n)
                self.assertEqual(len(set(cells)), n)
                result = estimate(plan)
                self.assertEqual(result["measured_output_tokens"], t)
                self.assertEqual(
                    result["historical_performance_proxy"]["components_s"]["formal"], s
                )
                if not flags:
                    self.assertEqual(
                        result["historical_performance_proxy"]["components_s"][
                            "warmup"
                        ],
                        w,
                    )
                self.assertEqual(result["production_check_windows"], 4 if flags else 0)
                self.assertEqual(plan[-1]["gate"], "fail-stop")

    def test_failed_switch_and_fault_evidence(self):
        from service import verify_switch, active_nccl_kernel

        initial = [
            dict(rank=r, enabled=True, keys=["op"], objects=[r + 100], widths=SPARSE)
            for r in (0, 1)
        ]
        after = [dict(row, enabled=False) for row in initial]
        verify_switch(initial, after, "A")
        for key, v in (
            ("objects", [42]),
            ("enabled", True),
            ("keys", ["other"]),
            ("rank", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_switch(initial, [after[0], dict(after[1], **{key: v})], "A")
        self.assertIsNone(active_nccl_kernel("NCCL INFO launch: ncclKernel_AllReduce"))
        self.assertIsNone(active_nccl_kernel(" 2 7 Finished ncclDevKernel_AllReduce"))
        self.assertTrue(active_nccl_kernel(" * 2 7 Active ncclDevKernel_AllReduce"))

    def test_budget_calibration_and_research_isolation(self):
        from budget import forecast

        jobs = matrix(options(["--gate", "performance", "--workload", "mixed8"]))
        j = jobs[1]
        write(self.root / "ready.json", dict(wall_s=20))
        write(
            self.root / "timed-windows.json", {"A-r0-mixed8": dict(wall_s=1, tok_s=352)}
        )
        update = forecast(jobs, partial=(j, self.root))
        self.assertTrue(update["first_round_tok_s"])
        self.assertLess(
            update["remaining"]["seconds"], estimate(jobs)["remaining"]["seconds"]
        )
        study = matrix(
            options(
                ["--profile", "full", "--gate", "performance", "--kv-budget", "same-kv"]
            )
        )
        self.assertEqual(estimate(study)["formal_or_smoke_windows"], 45)
        self.assertEqual(len(study), 2)

    def test_sources_and_buckets(self):
        o = options(["--profile", "core"])
        for j in matrix(o):
            if j["gate"] == "preflight":
                continue
            args = service_args(j, 8088, o)
            self.assertEqual("--additional-config" in args, j["arm"] == "C")
            self.assertIn("127.0.0.1", args)
            if j["gate"] != "performance":
                continue
            cfg = json.loads(args[args.index("--compilation-config") + 1])
            self.assertEqual(
                cfg["decode_cudagraph_capture_request_sizes"],
                list(range(1, 129)) if j["arm"] == "B" else SPARSE,
            )
            self.assertIn("witness.Metadata", args)
            self.assertEqual(
                "--num-gpu-blocks-override" in args, j["budget"] != "memory"
            )

    def test_freeze(self):
        self.assertEqual(sum(n for _, _, n, _ in requests_for("mixed8", 2)), 352)
        self.assertEqual(
            [len(p) for _, p, _, _ in requests_for("mixed8", 0)],
            [32, 128, 256, 511, 512, 1023, 1025, 4096],
        )
        for wave, counts in (
            ("azure64", [4190, 4552, 4136]),
            ("dynamic128", [2545] * 3),
        ):
            for r, n in enumerate(counts):
                a = requests_for(wave, r)
                self.assertEqual(sum(v[2] for v in a), n)
                if wave.startswith("azure"):
                    self.assertEqual((a[0][3], a[-1][3]), (0, 1))

    def test_frozen_historical_rounds(self):
        # Historical request constructors, intercepted before HTTP.
        import os, sys

        old = Path.cwd()
        with mock.patch.object(sys, "argv", ["test", "fixture"]):
            try:
                os.chdir(self.root)
                for name in ("inputs.json", "legacy-client.py", "azure-first.csv"):
                    (self.root / name).symlink_to(KIT / "history" / name)
                (self.root / "fixture").mkdir()
                (self.root / "fixture/endpoint").write_text("127.0.0.1:1")
                ns = {}
                exec((KIT / "history/wave.py").read_text(), ns)
                ns["burst"] = lambda label, ins, outs: list(zip(ins, outs))
                got = ns["run"]("mixed", 0)["requests"]
                self.assertEqual(
                    got, [(p, n) for _, p, n, _ in requests_for("mixed8", 0)]
                )
                exec((KIT / "history/workloads.py").read_text(), ns)
                ns["req"] = lambda tag, j, p, n, s: (p, n)
                with mock.patch("time.sleep"):
                    for r in (0, 1, 2):
                        got, records = ns["public_trace"](16, r)
                        spec = requests_for("azure16", r)
                        self.assertEqual(got, [(p, n) for _, p, n, _ in spec])
                        self.assertEqual(
                            [x[3] / records[-1][3] for x in records],
                            [x[3] for x in spec],
                        )
            finally:
                os.chdir(old)

    def test_corrupted_semantic_state(self):
        a = self.root / "a.npz"
        b = self.root / "b.npz"
        np.savez(a, conv=[1, 2, 3], kv=[4])
        np.savez(b, conv=[1, 2, 4])
        got = compare_files(a, b)
        self.assertEqual(got["different"], ["conv"])
        self.assertEqual(got["missing"], ["kv"])
        with self.assertRaisesRegex(ValueError, "UNCOVERED"):
            complete_state(a)

    def test_non_target_guard(self):
        p = self.root / "padPadded-slots-r0.json"
        rows = [
            ["k", 3, 4, 3, 3, [0], [-1]],
            ["canaries", [["layer", 0, "aa", "aa", 0]]],
        ]
        write(p, rows)
        self.assertEqual(guards(self.root, 0)["page_checks"], 1)
        rows[1][1][0][-2:] = ["bb", 1]
        write(p, rows)
        with self.assertRaisesRegex(ValueError, "page changed"):
            guards(self.root, 0)
        rows[0][-1] = [0]
        write(p, rows)
        with self.assertRaisesRegex(ValueError, "dummy"):
            guards(self.root, 0)

    def test_missing_or_divergent_rank(self):
        rows = [
            dict(
                op=op,
                depth=d,
                live=3,
                physical=4,
                prefill=False,
                path="graph",
                required=True,
                req=["width3s0", "width3s1", "width3s2"],
                pos=[5] * 3,
            )
            for op, d in (
                ("prelude", 0),
                ("core", 0),
                ("core", 1),
                ("core", 2),
                ("coda", 2),
            )
        ]
        write(self.root / "coverage-r0.json", rows)
        with self.assertRaises(FileNotFoundError):
            paths(self.root, "coverage", [3])
        write(self.root / "coverage-r1.json", rows)
        paths(self.root, "coverage", [3])
        with self.assertRaisesRegex(ValueError, "UNCOVERED"):
            paths(self.root, "coverage", [5])
        rows[-1]["path"] = "eager"
        write(self.root / "coverage-r1.json", rows)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            paths(self.root, "coverage", [3])

    def test_capacity_mismatch(self):
        jobs = []
        for i in (1, 2):
            root = self.root / str(i)
            root.mkdir()
            write(
                root / "capacity.json",
                dict(logical_tokens=32, physical_blocks=8, groups=[i]),
            )
            jobs.append((dict(budget="fixed", arm="A", waves=[]), root))
        with self.assertRaisesRegex(ValueError, "fixed KV geometry"):
            performance(jobs, self.root)

    def test_local_stream_and_truncation(self):
        class API(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                n = body["max_tokens"] - self.server.missing
                for _ in range(n):
                    self.wfile.write(b'data: {"choices":[{"token_ids":[42]}]}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), API) as srv:
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                srv.missing = 0
                url = f"http://127.0.0.1:{srv.server_port}"
                dest = self.root / "window.json"
                result = window(url, "mixed8", 0, dest, 5)
                self.assertEqual(
                    (result["successful_tokens"], result["failed"]), (352, 0)
                )
                dest = self.root / "truncated.json"
                srv.missing = 1
                with self.assertRaisesRegex(RuntimeError, "failed requests"):
                    window(url, "mixed8", 0, dest, 5)
                self.assertEqual(
                    json.loads(dest.read_text())["summary"]["actual_received_tokens"],
                    344,
                )
            finally:
                srv.shutdown()
                th.join()


if __name__ == "__main__":
    unittest.main()


class Geometry(unittest.TestCase):
    def test_matched_history_requires_actual_replay_geometry(self):
        from analysis import matched_geometry

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            rows = []
            for w in (3, 5, 7):
                physical = 4 if w == 3 else 8
                for pos in range(32, 36):
                    for op, d in (
                        ("prelude", 0),
                        ("core", 0),
                        ("core", 1),
                        ("core", 2),
                        ("coda", 2),
                    ):
                        plan = [[f"qualC{w}s{i}", pos, 1, d, False] for i in range(w)]
                        rows.append(
                            [0, 0, "stage", [op, plan, physical, "FULL", "graph"], 0, 0]
                        )
            f = root / "padPadded-rank0.json"
            write(f, dict(rows=rows))
            matched_geometry(root, 0, "Padded")
            rows[-1][3][2] = 7
            write(f, dict(rows=rows))
            with self.assertRaisesRegex(ValueError, "unmatched"):
                matched_geometry(root, 0, "Padded")

    def test_dry_run_no_gpu_or_volume(self):
        import subprocess, sys

        r = subprocess.run(
            [sys.executable, KIT / "runner.py", "--dry-run", "--profile", "core"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(r.stdout)["formal_or_smoke_windows"], 72)


class SharedControls(unittest.TestCase):
    def test_scheduler_stays_paused_when_busy_or_failed(self):
        from service import switch_sparse

        with (
            tempfile.TemporaryDirectory() as t,
            mock.patch("requests.post") as post,
            mock.patch("requests.get") as get,
            mock.patch("service.rpc") as rpc,
        ):
            for metrics in (
                "",
                "vllm:num_requests_running 1\nvllm:num_requests_waiting 0",
                "vllm:num_requests_running 0\nvllm:num_requests_waiting 0",
            ):
                get.return_value.text = metrics
                rpc.return_value = []
                with self.assertRaises(ValueError):
                    switch_sparse("http://local", Path(t), "C", "shared")
                self.assertTrue(
                    all(call.args[0].endswith("/pause") for call in post.call_args_list)
                )
                self.assertFalse(
                    any(
                        "switch_qualified_sparse" in call.args
                        for call in rpc.call_args_list
                    )
                )

    def test_shared_recheck_is_mandatory_and_separate(self):
        from budget import windows

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            opt = options(
                [
                    "--profile",
                    "core",
                    "--gate",
                    "performance",
                    "--workload",
                    "mixed8",
                    "--shared-sparse",
                ]
            )
            selected = []
            for i, j in enumerate(matrix(opt)):
                if j["gate"] != "performance":
                    continue
                dest = root / str(i)
                dest.mkdir()
                selected.append((j, dest))
                write(dest / "capacity.json", {"logical_tokens": 32})
                for m, w, r in windows(j):
                    rec = dict(
                        wave=w,
                        round=r,
                        summary=dict(
                            failed=0,
                            tok_s=10,
                            **dict.fromkeys(["ttft_ms", "itl_ms", "tpot_ms", "e2e_ms"]),
                        ),
                        requests=[dict(source_row=1, ids=[42])],
                    )
                    write(dest / f"{m}-r{r}-{w}.json", rec)
                    write(
                        dest / f"paths-{m}-{w}.json",
                        [dict(rank=n, counts={"g": 1}) for n in (0, 1)],
                    )
            results = performance(selected, root)
            self.assertEqual(
                [r["rounds"] for r in results], [dict.fromkeys("ABCD", 3)] * 2
            )
            j, d = next((j, d) for j, d in selected if j["role"] == "production-check")
            f = d / f"{j['arm']}-r0-mixed8.json"
            bad = json.loads(f.read_text())
            bad["requests"][0]["ids"] = [19]
            write(f, bad)
            with self.assertRaisesRegex(ValueError, "cold production"):
                performance(selected, root)
