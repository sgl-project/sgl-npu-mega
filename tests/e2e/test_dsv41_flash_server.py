"""End-to-end serving smoke for DeepSeek-V4.1-Flash + DSPARK AscendC megakernels.

Boots ``scripts/launch.sh mega_spec_no_fuse_draft`` against ``MODEL`` with
BS=1/4/8 captured graphs, checks ``/health`` and greedy generation across
BS=1, 4, and 8, and verifies that non-host DeepSeek-V4.1-Flash target and draft
replays served the requests with zero tracebacks.

Skips when ``MODEL`` is unset so the file stays safe to discover on CPU.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
TARGET_BLADERT_RE = re.compile(r"Ascend MK dispatch=dsv41_flash_bladert_target\b")
DRAFT_BLADERT_RE = re.compile(r"Ascend MK dispatch=dsv41_flash_bladert_draft\b")
TARGET_NATIVE_RE = re.compile(r"Ascend MK dispatch=dsv41_flash_native_target\b")
DRAFT_NATIVE_RE = re.compile(r"Ascend MK dispatch=dsv41_flash_native_draft\b")


def _expected_dsv41_route_patterns(
    mode: str, env: dict[str, str] | None = None
) -> tuple[list[re.Pattern[str]], list[re.Pattern[str]]]:
    """Return ``(must_match, must_not_match)`` log regexes for the intended mode.

    When BladeRT is enabled (default), BladeRT dispatch markers are required even if
    a negative-control override such as ``SGLANG_NPU_DSV41_BLADERT_*_MIN_BS=9`` pushes
    BS 1/4/8 onto native replay, preventing the smoke from falsely claiming BladeRT coverage.
    """
    src = os.environ if env is None else env
    must_match: list[re.Pattern[str]] = []
    must_not_match: list[re.Pattern[str]] = []

    def _flag(name: str, default: bool = True) -> bool:
        raw = src.get(name)
        if raw is None or not raw.strip():
            return default
        return raw.strip().lower() not in ("0", "false", "no", "n", "off")

    if _flag("SGLANG_NPU_DSV41_BLADERT_TARGET", True):
        must_match.append(TARGET_BLADERT_RE)
    else:
        must_match.append(TARGET_NATIVE_RE)
        must_not_match.append(TARGET_BLADERT_RE)

    if mode in ("mega_spec_no_fuse_draft", "mega_spec_fused_draft"):
        if _flag("SGLANG_NPU_DSV41_BLADERT_DRAFT", True):
            must_match.append(DRAFT_BLADERT_RE)
        else:
            must_match.append(DRAFT_NATIVE_RE)
            must_not_match.append(DRAFT_BLADERT_RE)

    return must_match, must_not_match


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def http_get(url: str, timeout: float = 10.0) -> int:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return int(response.status)


def http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


class Dsv41FlashServerSmokeTests(unittest.TestCase):
    server: subprocess.Popen | None = None
    log_path: Path | None = None
    log_file = None
    port: int = 0

    @classmethod
    def setUpClass(cls):
        model = os.environ.get("MODEL")
        if not model:
            raise unittest.SkipTest("MODEL is not set; the e2e smoke needs a checkpoint")
        cls.port = free_port()
        cls.log_path = Path(tempfile.mkdtemp(prefix="dsv41-e2e-smoke-")) / "server.log"
        mode = os.environ.get("E2E_MODE", "mega_spec_no_fuse_draft")
        env = dict(
            os.environ,
            MODEL=model,
            MODEL_PROFILE="dsv41_flash",
            HOST=HOST,
            PORT=str(cls.port),
            MAX_RUNNING_REQUESTS=os.environ.get("MAX_RUNNING_REQUESTS", "8"),
            CUDA_GRAPH_BS=os.environ.get("CUDA_GRAPH_BS", "1,4,8"),
        )
        launch = ROOT / "scripts" / "launch.sh"
        script = f"exec bash {shlex.quote(str(launch))} {shlex.quote(mode)}"
        cls.log_file = cls.log_path.open("w", encoding="utf-8")
        cls.server = subprocess.Popen(
            ["bash", "-c", script],
            cwd=ROOT,
            env=env,
            stdout=cls.log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    @classmethod
    def tearDownClass(cls):
        if cls.server is not None and cls.server.poll() is None:
            os.killpg(os.getpgid(cls.server.pid), signal.SIGTERM)
            try:
                cls.server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(cls.server.pid), signal.SIGKILL)
        if cls.log_file is not None:
            cls.log_file.close()

    def log_tail(self, lines: int = 40) -> str:
        if self.log_path is None or not self.log_path.exists():
            return "(no server log)"
        text = self.log_path.read_text(encoding="utf-8", errors="ignore")
        return "\n".join(text.splitlines()[-lines:])

    def _run_greedy_batch(self, base: str, model_id: str, batch_size: int) -> list[str]:
        max_tokens = int(os.environ.get("E2E_MAX_TOKENS", "32"))

        def _one(idx: int) -> str:
            answer = http_json(
                f"{base}/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Compute {idx + 1} + {idx + 2} and reply briefly.",
                        }
                    ],
                    "max_tokens": max_tokens,
                    "temperature": 0,
                },
            )
            return str(answer["choices"][0]["message"]["content"])

        if batch_size == 1:
            return [_one(0)]
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            return list(pool.map(_one, range(batch_size)))

    def test_server_answers_and_dsv41_megakernel_served_it(self):
        deadline = time.time() + float(os.environ.get("E2E_READY_TIMEOUT", "3600"))
        base = f"http://{HOST}:{self.port}"
        healthy = False
        while time.time() < deadline:
            if self.server is not None and self.server.poll() is not None:
                self.fail(f"server exited with {self.server.returncode}\n{self.log_tail()}")
            try:
                if http_get(f"{base}/health", timeout=10) == 200:
                    healthy = True
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                time.sleep(10)
        self.assertTrue(healthy, f"server /health did not become ready\n{self.log_tail()}")

        models = http_json(f"{base}/v1/models", timeout=30)
        model_id = models["data"][0]["id"]

        for bs in (1, 4, 8):
            with self.subTest(batch_size=bs):
                outputs = self._run_greedy_batch(base, model_id, bs)
                self.assertEqual(len(outputs), bs)
                for text in outputs:
                    self.assertTrue(text.strip(), f"empty completion in BS={bs}")

        log = self.log_path.read_text(encoding="utf-8", errors="ignore")
        mode = os.environ.get("E2E_MODE", "mega_spec_no_fuse_draft")
        must_match, must_not_match = _expected_dsv41_route_patterns(mode)
        for pattern in must_match:
            self.assertRegex(
                log,
                pattern,
                f"expected route marker {pattern.pattern!r} missing in server log for mode={mode}\n"
                f"{self.log_tail()}",
            )
        for pattern in must_not_match:
            self.assertNotRegex(
                log,
                pattern,
                f"unexpected route marker {pattern.pattern!r} found in server log for mode={mode}\n"
                f"{self.log_tail()}",
            )
        # Ignore SGLang's benign startup race where post-warmup freeze_gc polls
        # /freeze_gc before Uvicorn binds under --skip-server-warmup.
        filtered_log = re.sub(
            r"post-warmup freeze_gc failed\n[\s\S]*?"
            r"requests\.exceptions\.ConnectionError:[^\n]*/freeze_gc[^\n]*",
            "",
            log,
        )
        self.assertNotIn("Traceback (most recent call last)", filtered_log, self.log_tail())


if __name__ == "__main__":
    sys.exit(unittest.main())
