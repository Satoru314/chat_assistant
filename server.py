from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Iterable

import aiohttp
import numpy as np
import openwakeword
import resampy
from aiohttp import web
from openwakeword.model import Model


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"


def available_model_names() -> list[str]:
    return sorted(getattr(openwakeword, "models", {}).keys())


def resolve_model_paths(model_names: Iterable[str], model_paths: Iterable[str]) -> list[str]:
    resolved = [str(Path(path).expanduser().resolve()) for path in model_paths]

    known_models = getattr(openwakeword, "models", {})
    for name in model_names:
        if name not in known_models:
            choices = ", ".join(available_model_names()) or "none"
            raise SystemExit(f"Unknown model '{name}'. Available models: {choices}")
        resolved.append(known_models[name]["model_path"])

    if not resolved:
        resolved.append(known_models["alexa"]["model_path"])

    return resolved


def create_model(model_paths: list[str], vad_threshold: float) -> Model:
    signature = inspect.signature(Model)
    kwargs = {"vad_threshold": vad_threshold}

    if "wakeword_model_paths" in signature.parameters:
        kwargs["wakeword_model_paths"] = model_paths
    else:
        kwargs["wakeword_models"] = model_paths

    if "inference_framework" in signature.parameters:
        kwargs["inference_framework"] = "onnx"

    return Model(**kwargs)


def to_pcm16_16khz(audio_bytes: bytes, sample_rate: int) -> np.ndarray:
    if len(audio_bytes) % 2 == 1:
        audio_bytes += b"\x00"

    audio = np.frombuffer(audio_bytes, dtype=np.int16)
    if sample_rate == 16000:
        return audio

    resampled = resampy.resample(audio.astype(np.float32), sample_rate, 16000)
    return np.clip(resampled, -32768, 32767).astype(np.int16)


def json_message(payload: dict) -> str:
    return json.dumps(payload, separators=(",", ":"))


def build_app(args: argparse.Namespace) -> web.Application:
    model_paths = resolve_model_paths(args.model, args.model_path)
    wake_model = create_model(model_paths, args.vad_threshold)
    loaded_models = list(wake_model.models.keys())

    async def index_handler(_: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC_DIR / "index.html")

    async def health_handler(_: web.Request) -> web.Response:
        return web.json_response({"ok": True, "models": loaded_models})

    async def websocket_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        wake_model.reset()
        sample_rate = 48000
        pending = np.array([], dtype=np.int16)
        last_score_sent = 0.0
        last_activation = 0.0

        await ws.send_str(
            json_message(
                {
                    "type": "ready",
                    "models": loaded_models,
                    "threshold": args.threshold,
                    "chunkSamples": args.chunk_samples,
                }
            )
        )

        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue

                if payload.get("type") == "config":
                    sample_rate = int(payload["sampleRate"])
                    wake_model.reset()
                    pending = np.array([], dtype=np.int16)
                    await ws.send_str(json_message({"type": "configured", "sampleRate": sample_rate}))
                continue

            if msg.type == aiohttp.WSMsgType.ERROR:
                print(f"websocket error: {ws.exception()}")
                break

            if msg.type != aiohttp.WSMsgType.BINARY:
                continue

            incoming = to_pcm16_16khz(msg.data, sample_rate)
            pending = np.concatenate((pending, incoming))

            while len(pending) >= args.chunk_samples:
                frame = pending[: args.chunk_samples]
                pending = pending[args.chunk_samples :]

                predictions = wake_model.predict(frame)
                scores = {name: float(score) for name, score in predictions.items()}
                now = time.monotonic()

                if now - last_score_sent >= args.score_interval:
                    await ws.send_str(json_message({"type": "scores", "scores": scores}))
                    last_score_sent = now

                activated = [
                    {"model": name, "score": score}
                    for name, score in scores.items()
                    if score >= args.threshold
                ]
                if activated and now - last_activation >= args.cooldown:
                    activated.sort(key=lambda item: item["score"], reverse=True)
                    top = activated[0]
                    await ws.send_str(
                        json_message(
                            {
                                "type": "wake",
                                "model": top["model"],
                                "score": top["score"],
                                "scores": scores,
                                "time": time.time(),
                            }
                        )
                    )
                    print(f"wake detected: {top['model']} score={top['score']:.3f}")
                    last_activation = now

        return ws

    app = web.Application()
    app.add_routes(
        [
            web.get("/", index_handler),
            web.get("/health", health_handler),
            web.get("/ws", websocket_handler),
        ]
    )
    app["loaded_models"] = loaded_models
    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal openWakeWord browser demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=9000, type=int)
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Built-in model name. Defaults to alexa. Can be repeated.",
    )
    parser.add_argument(
        "--model-path",
        action="append",
        default=[],
        help="Path to a custom ONNX wake word model. Can be repeated.",
    )
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--cooldown", default=1.5, type=float)
    parser.add_argument("--vad-threshold", default=0.0, type=float)
    parser.add_argument("--chunk-samples", default=1280, type=int)
    parser.add_argument("--score-interval", default=0.2, type=float)
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print bundled model names and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_models:
        for name in available_model_names():
            print(name)
        return

    app = build_app(args)
    models = ", ".join(app["loaded_models"])
    print(f"Loaded wake word models: {models}")
    print(f"Open http://{args.host}:{args.port}")
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
