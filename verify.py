"""Check camera preprocessing, split isolation, saved inference, and live protocol."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import cv2
import numpy as np
from common import load_rows, preprocess

async def probe(port, image, eio=3):
    import aiohttp
    async with aiohttp.ClientSession() as session:
        async with session.get(f"http://127.0.0.1:{port}/health") as response:
            assert response.status == 200
            before = await response.json()
        async with session.ws_connect(f"http://127.0.0.1:{port}/socket.io/?EIO={eio}&transport=websocket") as ws:
            for _ in range(10):
                welcome = await ws.receive(timeout=15)
                if welcome.type == aiohttp.WSMsgType.TEXT and welcome.data == '40':
                    break
            else:
                raise AssertionError("Socket.IO namespace handshake failed")
            data = {"speed":"8,0000", "steering_angle":"0", "throttle":"0", "image":base64.b64encode(image).decode()}
            await ws.send_str('42'+json.dumps(["telemetry", data]))
            for _ in range(10):
                msg = await ws.receive(timeout=15)
                if msg.type == aiohttp.WSMsgType.TEXT and msg.data.startswith('42'):
                    event, control = json.loads(msg.data[2:])
                    if event == "steer":
                        angle, throttle = float(control["steering_angle"]), float(control["throttle"])
                        assert np.isfinite(angle) and -1 <= angle <= 1
                        assert np.isfinite(throttle) and -.6 <= throttle <= .65
                        async with session.get(f"http://127.0.0.1:{port}/health") as response:
                            after = await response.json()
                        if after["frames"] > before["frames"]:
                            print(f"PASS Unity EIO={eio} URL -> model -> steering/throttle")
                            return
            raise AssertionError("No steering response to telemetry")

def main():
    p = argparse.ArgumentParser(); p.add_argument("--port", type=int); args = p.parse_args()
    from model import split_rows, build_model
    rows = load_rows("data/data/driving_log.csv")
    train, val = split_rows(len(rows), 42)
    assert not set(train) & set(val)
    assert not set(train // 100) & set(val // 100)
    assert .1 <= len(val)/len(rows) <= .2
    assert all(abs(int(t)-int(v)) > 5 for t in train for v in val if abs(int(t)//100-int(v)//100)<=1)
    print(f"PASS split: {len(train)} train, {len(val)} validation, no neighboring row leakage")
    image = rows[0][0][0].read_bytes()
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(image,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    processed = preprocess(rgb)
    assert processed.shape == (66,200,3) and processed.dtype == np.uint8
    cache = np.load("data/camera-cache.npy", mmap_mode="r")
    assert np.array_equal(processed, cache[0,0])
    print("PASS live JPEG preprocessing equals training cache")
    import tensorflow as tf
    model = tf.keras.models.load_model("models/model.keras", compile=False) if Path("models/model.keras").exists() else build_model()
    assert model.count_params() == 252219
    output = model(processed[None].astype(np.float32), training=False).numpy()
    assert output.shape == (1,1) and np.isfinite(output).all()
    print(f"PASS NVIDIA architecture and inference: {model.count_params()} parameters, output {output[0,0]:.6f}")
    if args.port:
        asyncio.run(probe(args.port, image, 3))
        asyncio.run(probe(args.port, image, 4))

if __name__ == "__main__": main()
