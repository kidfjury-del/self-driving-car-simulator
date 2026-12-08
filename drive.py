"""Local-only Socket.IO bridge for Udacity's 2017 simulator protocol."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import argparse
import base64
import csv
import json
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import socketio
from aiohttp import web
import tensorflow as tf
from common import preprocess

# Recordings are split into one-minute files (at 20 fps). An MP4 only becomes
# playable once its writer is released, so closing the console window or
# killing the process now loses at most the current minute, not the whole run.
SEGMENT_FRAMES = 20 * 60

def number(value):
    return float(str(value).replace(",", ".").replace(" ", ""))

class CurrentPythonManager(socketio.AsyncManager):
    """Keep the simulator's old wire protocol without passing coroutines to wait()."""
    async def emit(self, event, data, namespace, room=None, skip_sid=None, callback=None, **kwargs):
        if namespace not in self.rooms or room not in self.rooms[namespace]:
            return
        skipped = skip_sid if isinstance(skip_sid, list) else [skip_sid]
        for sid in list(self.get_participants(namespace, room)):
            if sid not in skipped:
                ack = self._generate_ack_id(sid, namespace, callback) if callback is not None else None
                await self.server._emit_internal(sid, event, data, namespace, ack)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", default="models/model.keras")
    p.add_argument("--speed", type=float, default=12, help="Target speed in simulator mph")
    p.add_argument("--port", type=int, default=4567)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    model = tf.keras.models.load_model(args.model, compile=False)
    @tf.function(input_signature=[tf.TensorSpec([1,66,200,3], tf.float32)])
    def predict(x): return model(x, training=False)
    predict(tf.zeros([1,66,200,3]))
    sio = socketio.AsyncServer(async_mode="aiohttp", async_handlers=False, client_manager=CurrentPythonManager())
    @web.middleware
    async def unity_protocol(request, handler):
        # This frozen Unity build serializes EIO=4 in its scene URL although its
        # SocketIOComponent uses the older handshake and client-ping protocol.
        if request.path.startswith("/socket.io/") and request.query.get("EIO") == "4":
            query = request.rel_url.query.copy(); query["EIO"] = "3"
            request = request.clone(rel_url=request.rel_url.with_query(query))
        return await handler(request)
    app = web.Application(middlewares=[unity_protocol]); sio.attach(app)
    run = Path("logs") / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    f = (run / "telemetry.csv").open("w", newline="")
    writer = csv.writer(f); writer.writerow(["seconds", "speed_mph", "steering", "throttle", "target_mph", "inference_ms"])
    state = {"frames":0, "started":None, "video":None, "video_frames":0, "segment":0, "last_print":0}
    async def control(sid, steering, throttle):
        await sio.emit("steer", {"steering_angle":format(steering,".6f"), "throttle":format(throttle,".6f")}, room=sid)
    @sio.on("connect")
    async def connect(sid, environ):
        print(f"Simulator connected: {sid}", flush=True)
        state["started"] = time.monotonic()
        await control(sid, 0, 0)
    @sio.on("telemetry")
    async def telemetry(sid, data):
        if not data or not data.get("image"):
            await sio.emit("manual", {}, room=sid); return
        try:
            raw = np.frombuffer(base64.b64decode(data["image"]), np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError("Invalid telemetry JPEG")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            start = time.perf_counter()
            steering = float(np.clip(predict(preprocess(rgb)[None].astype(np.float32)).numpy()[0,0], -1, 1))
            ms = (time.perf_counter()-start)*1000
            speed = number(data["speed"])
            target = max(7., args.speed * (1 - min(abs(steering), .6)))
            throttle = float(np.clip(.15 + .12*(target-speed), -.6, .65))
            await control(sid, steering, throttle)
            elapsed = time.monotonic() - state["started"]
            writer.writerow([elapsed, speed, steering, throttle, target, ms])
            state["frames"] += 1
            if args.record:
                if state["video"] is None or state["video_frames"] >= SEGMENT_FRAMES:
                    if state["video"] is not None: state["video"].release()
                    h,w = bgr.shape[:2]
                    path = run / f"camera-{state['segment']:03d}.mp4"
                    state["video"] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w,h))
                    if not state["video"].isOpened(): raise RuntimeError("Cannot open video writer")
                    state["segment"] += 1; state["video_frames"] = 0
                cv2.putText(bgr, f"{speed:.1f} mph steer {steering:+.3f}", (5,18), cv2.FONT_HERSHEY_SIMPLEX, .4, (0,255,0), 1)
                state["video"].write(bgr); state["video_frames"] += 1
            if elapsed - state["last_print"] >= 5:
                f.flush(); state["last_print"] = elapsed
                print(f"{elapsed:.0f}s | {speed:.1f} mph | steer {steering:+.3f} | {ms:.0f} ms", flush=True)
        except Exception as exc:
            print(f"Telemetry failed: {exc}", flush=True)
            await control(sid, 0, -.6)
    async def health(request):
        return web.json_response({"model":str(Path(args.model).resolve()),"frames":state["frames"],"target_speed":args.speed})
    app.router.add_get("/health", health)
    async def cleanup(app):
        f.close()
        if state["video"] is not None: state["video"].release()
        (run/"summary.json").write_text(json.dumps({"frames":state["frames"],"target_speed":args.speed,"model":args.model,
            "lap_verified":False,"note":"Telemetry has no position/off-road fields. Visually verify laps; video uses fixed 20 fps."}, indent=2))
    app.on_cleanup.append(cleanup)
    print(f"Model ready. Select Lake Track / Autonomous in the simulator. Log: {run}", flush=True)
    web.run_app(app, host="127.0.0.1", port=args.port, shutdown_timeout=2)

if __name__ == "__main__": main()
