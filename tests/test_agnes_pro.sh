#!/usr/bin/env bash
# Agnes 3.1 Pro on the Qwen4-Exp trunk, with the checkpoint's own template and vision tower.
set -euo pipefail
source "$(dirname "$0")/_lib_models.sh"
model=$(find_fitting_model rbourgeat/Agnes-3.1-Pro-oQ4e Agnes-AI/Agnes-3.1-Pro) || {
    echo "SKIP: no fitting Agnes 3.1 Pro pack"
    exit 0
}
PYTHONPATH="$(dirname "$0")" python3 - "$model" "${1:-11467}" <<'PY'
import base64, json, os, subprocess, sys, tempfile, urllib.request
from pathlib import Path
from lib.server import wait_health, stop

model, port = sys.argv[1:]
base = "http://127.0.0.1:" + port
binary = os.getenv("MLX_SERVE_BIN", "./zig-out/bin/mlx-serve")

def ask(content, **options):
    body = dict(messages=[dict(role="user", content=content)], temperature=0, max_tokens=256, **options)
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        message = json.load(response)["choices"][0]["message"]
    print(message, flush=True)
    return message

with tempfile.TemporaryDirectory() as home:
    server = subprocess.Popen([binary, "--model", model, "--serve", "--host", "127.0.0.1", "--port", port,
                               "--log-level", "info"], env=dict(os.environ, HOME=home))
    try:
        wait_health(base, 600, server)
        reply = ask("What is 14 + 9? Answer with just the number.", reasoning_effort="low")
        assert reply.get("reasoning_content") and "23" in reply["content"]
        filler = "The sky is blue. " * 350
        reply = ask(filler + "The secret code is PELICAN-42. " + filler +
                    "What is the secret code? Answer only with the code.", enable_thinking=False)
        assert "PELICAN-42" in reply["content"] and not reply.get("reasoning_content")
        tool = dict(name="get_weather", description="Current weather for a city",
                    parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"]))
        reply = ask("Use get_weather to check the weather in Berlin.", enable_thinking=False,
                    tools=[dict(type="function", function=tool)])
        call = reply["tool_calls"][0]["function"]
        assert call["name"] == "get_weather" and "Berlin" in json.loads(call["arguments"])["city"]
        image = base64.b64encode(Path("tests/fixtures/house.jpeg").read_bytes()).decode()
        reply = ask([dict(type="text", text="What is the main subject of this photo? One word."),
                     dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + image))],
                    enable_thinking=False)
        assert "house" in reply["content"].lower() and not reply.get("reasoning_content")
    finally:
        stop(server)
PY
