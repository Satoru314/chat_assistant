# chat_assistant

Minimal openWakeWord experiment for a local browser-based voice assistant.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python server.py
```

Open http://127.0.0.1:9000 and press `Start listening`.

By default the demo loads the bundled `alexa` model. List bundled models:

```bash
.venv/bin/python server.py --list-models
```

Run with another bundled model:

```bash
.venv/bin/python server.py --model hey_jarvis
```

Run with a custom ONNX model:

```bash
.venv/bin/python server.py --model-path /path/to/custom_model.onnx
```

Useful tuning options:

```bash
.venv/bin/python server.py --threshold 0.6 --cooldown 2.0 --vad-threshold 0.2
```

## Notes

- The browser captures microphone audio and streams 16-bit PCM over WebSocket.
- The Python server resamples audio to 16 kHz and feeds openWakeWord.
- `localhost` is allowed for browser microphone access without HTTPS.
- This setup avoids direct Linux/WSL microphone access and PortAudio.
