"""Low-latency FoundationStereo server for a dedicated RunPod GPU pod.

The serverless queue added ~2-3s of overhead around ~0.21s of inference, so
on a dedicated pod the laptop POSTs straight to this server instead.

    POST /disparity?iters=16      (header X-Token: <POD_TOKEN>)
        body: 4-byte big-endian length L, then L bytes of left JPEG, then the right JPEG
              (already rectified and downscaled by the client; no base64)
        200:  application/octet-stream, zlib(float16 disparity, row-major)
              headers X-Shape: "H,W", X-Infer-S, X-Total-S
    GET /health                   (header X-Token) -> {"ok": true, "idle_s": ..., ...}

Auto-stop: if no authenticated request arrives for IDLE_STOP_SEC, the pod
stops ITSELF (see self_stop()). This is the layer that still works when the
laptop is off; the laptop's watcher and cron watchdog are independent extra
layers. The pod runs with restarts.policy=NEVER and this server as PID 1, so
a crash (or the idle exit) stops the pod instead of restarting it.

Env: POD_TOKEN (required), IDLE_STOP_SEC (default 1200), PORTS (default "8000,8001").
"""
import hmac
import json
import queue
import signal
import os
import struct
import sys
import threading
import time
import traceback
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch

import handler as fs  # model loading + FoundationStereo imports (serverless start is guarded)
from core.utils.utils import InputPadder

POD_TOKEN = os.environ.get("POD_TOKEN", "")
IDLE_STOP_SEC = float(os.environ.get("IDLE_STOP_SEC", "1200"))
# 8000 is exposed through RunPod's HTTPS proxy (encrypted), 8001 as a direct TCP
# port (lower latency, plain HTTP); the client picks one.
PORTS = [int(p) for p in os.environ.get("PORTS", "8000,8001").split(",")]
MAX_BODY = 8 * 1024 * 1024

if len(POD_TOKEN) < 24:
    sys.exit("POD_TOKEN env var missing or too short -- refusing to serve unauthenticated")

# ALL GPU work runs on ONE dedicated thread. cuDNN/cuBLAS handles and the
# cudnn.benchmark autotune cache are per-thread: with a thread per HTTP
# connection, every new connection re-autotuned for ~8.7s (measured 2026-12-13).
_jobs = queue.Queue()
_last_activity = time.time()
_started = time.time()
_requests = 0


def log(msg):
    print(f"[pod_server {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def infer(left_bgr, right_bgr, iters):
    model = fs._load_model()
    img0 = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
    img1 = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
    H, W = img0.shape[:2]
    t0 = torch.as_tensor(img0).to(fs._device).float()[None].permute(0, 3, 1, 2)
    t1 = torch.as_tensor(img1).to(fs._device).float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(t0.shape, divis_by=32, force_square=False)
    t0, t1 = padder.pad(t0, t1)
    with torch.no_grad(), torch.autocast("cuda", enabled=fs._device.type == "cuda"):
        disp = model.forward(t0, t1, iters=iters, test_mode=True)
    disp = padder.unpad(disp.float())
    return disp.data.cpu().numpy().reshape(H, W)


def _gpu_worker():
    while True:
        args, done = _jobs.get()
        try:
            done["result"] = infer(*args)
        except BaseException as e:
            done["error"] = e
        finally:
            done["event"].set()


def run_on_gpu(left, right, iters, timeout=120):
    done = {"event": threading.Event()}
    _jobs.put(((left, right, iters), done))
    if not done["event"].wait(timeout):
        raise TimeoutError("inference timed out")
    if "error" in done:
        raise done["error"]
    return done["result"]


def self_stop(reason):
    """Stop this pod from inside by ending the container's main process.

    The pod is created with restarts.policy=NEVER and this server as the
    container command (PID 1), and RunPod stops a NEVER-policy pod when PID 1
    exits -- so exiting IS the stop, and no RunPod API key has to live on the
    pod. (Independent layers: the stopAt lease that RunPod enforces server-side,
    and the laptop's cron watchdog.)"""
    log(f"self-stop: {reason} -- exiting so the pod stops")
    sys.stdout.flush()
    os._exit(0)


def idle_watcher():
    while True:
        time.sleep(30)
        idle = time.time() - _last_activity
        if idle > IDLE_STOP_SEC:
            self_stop(f"idle {idle / 60:.1f} min > {IDLE_STOP_SEC / 60:.0f} min")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # keep-alive: no new TCP/TLS setup per request

    def log_message(self, fmt, *args):
        pass

    def _authed(self):
        tok = self.headers.get("X-Token", "")
        return hmac.compare_digest(tok.encode(), POD_TOKEN.encode())

    def _send(self, code, body, ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        if code != 200:
            # The request body may be unread: close rather than let its bytes be
            # parsed as the next request on this keep-alive connection.
            self.close_connection = True
            headers = dict(headers or {}, Connection="close")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path != "/health":
            return self._send(404, {"error": "not found"})
        if not self._authed():
            return self._send(401, {"error": "bad token"})
        self._send(200, {"ok": True, "pid": os.getpid(), "model_loaded": fs._model is not None,
                         "device": str(fs._device),
                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                         "idle_s": round(time.time() - _last_activity, 1),
                         "idle_stop_s": IDLE_STOP_SEC, "uptime_s": round(time.time() - _started),
                         "requests": _requests})

    def do_POST(self):
        global _last_activity, _requests
        url = urlparse(self.path)
        if url.path != "/disparity":
            return self._send(404, {"error": "not found"})
        if not self._authed():
            return self._send(401, {"error": "bad token"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = -1
        if n <= 4 or n > MAX_BODY:
            return self._send(400, {"error": f"bad body size {n}"})
        body = self.rfile.read(n)
        t_start = time.time()
        try:
            (llen,) = struct.unpack(">I", body[:4])
            if not 0 < llen < n - 4:
                return self._send(400, {"error": f"bad left-image length {llen} for body of {n} bytes"})
            left = cv2.imdecode(np.frombuffer(body[4:4 + llen], np.uint8), cv2.IMREAD_COLOR)
            right = cv2.imdecode(np.frombuffer(body[4 + llen:], np.uint8), cv2.IMREAD_COLOR)
            if left is None or right is None or left.shape != right.shape:
                return self._send(400, {"error": "could not decode left/right JPEGs of equal size"})
            iters = int(parse_qs(url.query).get("iters", ["16"])[0])
            iters = max(1, min(iters, 32))
            t_inf = time.time()
            disp = run_on_gpu(left, right, iters)
            infer_s = time.time() - t_inf
            fmt = parse_qs(url.query).get("fmt", ["f16"])[0]
            if fmt == "u16q5":
                # disparity * 32 as uint16 (1/32 px steps, max 2047 px) -- far finer than the
                # model's accuracy and compresses much better than float16 noise bits
                q = np.clip(np.nan_to_num(disp, nan=0, posinf=0, neginf=0) * 32 + 0.5, 0, 65535).astype(np.uint16)
                blob = zlib.compress(q.tobytes(), 6)
            else:
                fmt = "f16"
                blob = zlib.compress(np.ascontiguousarray(disp, dtype=np.float16).tobytes(), 1)
            _requests += 1
            _last_activity = time.time()   # only successful inferences keep the pod alive
            self._send(200, blob, "application/octet-stream",
                       {"X-Shape": f"{disp.shape[0]},{disp.shape[1]}", "X-Format": fmt,
                        "X-Infer-S": f"{infer_s:.4f}", "X-Total-S": f"{time.time() - t_start:.4f}"})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": str(e)[:500]})


def main():
    # Prompt exit on RunPod's stop/stopAt (PID 1 otherwise ignores SIGTERM).
    signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
    # Start the idle watcher BEFORE loading the model, so a hung checkpoint load
    # or CUDA init still ends in an exit (and a stopped pod) after IDLE_STOP_SEC.
    threading.Thread(target=idle_watcher, daemon=True).start()
    torch.backends.cudnn.benchmark = True
    log("loading model...")
    fs._load_model()
    # Warm-up: first CUDA inference pays kernel selection / allocation costs.
    threading.Thread(target=_gpu_worker, daemon=True).start()
    # Warm up ON the GPU worker thread (where the autotune cache lives), with a
    # textured image so autotune sees realistic work.
    rng = np.random.default_rng(0)
    dummy = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    for _ in range(3):
        run_on_gpu(dummy, np.roll(dummy, -8, axis=1), 16)
    log(f"model ready on {fs._device}; serving on {PORTS}, idle auto-stop after {IDLE_STOP_SEC:.0f}s (pid {os.getpid()})")
    servers = [ThreadingHTTPServer(("0.0.0.0", p), Handler) for p in PORTS]
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    servers[0].serve_forever()


if __name__ == "__main__":
    main()
