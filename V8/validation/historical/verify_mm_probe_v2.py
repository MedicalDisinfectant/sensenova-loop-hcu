import argparse
import base64
import io
import json
import time
from pathlib import Path

import requests
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--version", required=True)
args = parser.parse_args()

url = "http://127.0.0.1:30000"

out = Path("correctness_mm_v2") / args.version
out.mkdir(parents=True, exist_ok=True)

r = requests.get(url + "/health", timeout=30)
r.raise_for_status()

r = requests.get(url + "/v1/models", timeout=30)
r.raise_for_status()
model = r.json()["data"][0]["id"]

r = requests.get(url + "/get_server_info", timeout=30)
r.raise_for_status()

(out / "server_info.json").write_text(
    json.dumps(r.json(), indent=2, ensure_ascii=False)
)

def make_image(color):
    image = Image.new("RGB", (224, 224), color)

    buf = io.BytesIO()
    image.save(buf, format="PNG")

    return (
        "data:image/png;base64,"
        + base64.b64encode(buf.getvalue()).decode()
    )

def image_item(color):
    return {
        "type": "image_url",
        "image_url": {
            "url": make_image(color),
        },
    }

RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)

cases = [
    (
        "red",
        [RED],
        "图片是什么颜色？只回答颜色名称。",
        ["红"],
    ),
    (
        "blue",
        [BLUE],
        "图片是什么颜色？只回答颜色名称。",
        ["蓝"],
    ),
    (
        "green",
        [GREEN],
        "图片是什么颜色？只回答颜色名称。",
        ["绿"],
    ),
    (
        "red_blue",
        [RED, BLUE],
        "按顺序回答两张图片的颜色，只回答颜色名称。",
        ["红", "蓝"],
    ),
    (
        "blue_red",
        [BLUE, RED],
        "按顺序回答两张图片的颜色，只回答颜色名称。",
        ["蓝", "红"],
    ),
    (
        "green_red",
        [GREEN, RED],
        "按顺序回答两张图片的颜色，只回答颜色名称。",
        ["绿", "红"],
    ),
    (
        "red_repeat",
        [RED],
        "图片是什么颜色？只回答颜色名称。",
        ["红"],
    ),
    (
        "blue_repeat",
        [BLUE],
        "图片是什么颜色？只回答颜色名称。",
        ["蓝"],
    ),
    (
        "red_blue_repeat",
        [RED, BLUE],
        "按顺序回答两张图片的颜色，只回答颜色名称。",
        ["红", "蓝"],
    ),
    (
        "text_regression",
        [],
        "17加25等于多少？只回答数字。",
        ["42"],
    ),
]

results = []

print("MODEL:", model)
print("VERSION:", args.version)
print("========== MM PROBE ==========")

for name, colors, prompt, expected in cases:

    content = [image_item(c) for c in colors]

    content.append({
        "type": "text",
        "text": prompt,
    })

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "temperature": 0,
        "max_tokens": 128,
        "stream": False,
    }

    row = {
        "case": name,
        "expected": expected,
        "payload": payload,
    }

    t0 = time.perf_counter()

    try:
        r = requests.post(
            url + "/v1/chat/completions",
            json=payload,
            timeout=300,
        )

        row["elapsed"] = time.perf_counter() - t0
        row["http_status"] = r.status_code
        row["raw_body"] = r.text

        if r.ok:
            data = r.json()
            row["response"] = data

            choice = data["choices"][0]

            text = choice["message"].get("content") or ""

            row["text"] = text
            final_answer = text.rsplit("</think>", 1)[-1].strip()
            row["final_answer"] = final_answer
            row["finish_reason"] = choice.get("finish_reason")
            row["usage"] = data.get("usage", {})

            if colors:
                import re

                observed = re.findall(r"[红蓝绿]", final_answer)

                row["observed"] = observed
                row["semantic_pass"] = observed == expected

            else:
                row["semantic_pass"] = final_answer == "42"

            row["ok"] = (
                row["semantic_pass"]
                and row["finish_reason"] != "length"
            )

        else:
            row["ok"] = False

    except Exception as e:
        row["elapsed"] = time.perf_counter() - t0
        row["ok"] = False
        row["error"] = repr(e)

    results.append(row)

    print(
        name,
        "PASS" if row["ok"] else "FAIL",
        "HTTP=" + str(row.get("http_status")),
        "elapsed=" + str(round(row["elapsed"], 3)),
        "output=" + str(
            row.get(
                "text",
                row.get("raw_body", row.get("error")),
            )
        ),
        flush=True,
    )

    (out / "results.json").write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        )
    )

passed = sum(r["ok"] for r in results)

by_name = {r["case"]: r for r in results}

repeat_pairs = [
    ("red", "red_repeat"),
    ("blue", "blue_repeat"),
    ("red_blue", "red_blue_repeat"),
]

stability = []

for a, b in repeat_pairs:
    x, y = by_name[a], by_name[b]

    equal = (
        x["ok"]
        and y["ok"]
        and x.get("text") == y.get("text")
    )

    stability.append({
        "case": a,
        "repeat": b,
        "text_equal": equal,
    })

    print("REPEAT:", a, "text_equal=", equal)

summary = {
    "version": args.version,
    "passed": passed,
    "total": len(results),
    "repeat_stability": stability,
    "all_probe_pass": passed == len(results),
}

(out / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("========== SUMMARY ==========")
print("MM_PROBE:", passed, "/", len(results))
print("MM_PROBE_PASS=" + str(passed == len(results)))
print("RESULT_DIR:", out)

raise SystemExit(0 if passed == len(results) else 1)
