#!/usr/bin/env python3
"""SenseNova V7/V8-MM functional regression. No server or model changes."""
import argparse
import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

COLORS = {"红": (235, 25, 20), "蓝": (25, 60, 235), "绿": (25, 200, 40)}
BASE = "http://127.0.0.1:30000"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_info(base):
    r = requests.get(base + "/server_info", timeout=30)
    if r.status_code in (404, 405):
        r = requests.get(base + "/get_server_info", timeout=30)
    r.raise_for_status()
    return r.json()


def final_answer(raw):
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    if "<think>" in raw.lower() or re.search(r"Thinking Process:", raw, re.I):
        return ""
    return raw.strip()


def normalize(text):
    return re.sub(r"[\s，、,。；;：:！!\"'“”*`]", "", text).replace("颜色", "色").replace("色", "")


def image_item(color):
    b = io.BytesIO()
    Image.new("RGB", (224, 224), COLORS[color]).save(b, format="PNG")
    return {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")
    }}


def video_item(assets, name, colors):
    video = assets / (name + ".mp4")
    frames = assets / name
    frames.mkdir(exist_ok=True)
    for i, color in enumerate([colors[0], colors[0], colors[1], colors[1]]):
        Image.new("RGB", (224, 224), COLORS[color]).save(frames / f"frame_{i:02d}.png")
    if not video.exists():
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is missing")
        tmp = assets / (name + ".tmp.mp4")
        subprocess.run([
            ffmpeg, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", "2", "-i", str(frames / "frame_%02d.png"),
            "-frames:v", "4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(tmp)
        ], check=True)
        tmp.replace(video)
    blob = video.read_bytes()
    return {"type": "video_url", "video_url": {
        "url": "data:video/mp4;base64," + base64.b64encode(blob).decode("ascii")
    }}, hashlib.sha256(blob).hexdigest()


def message(prompt, items=()):
    return {"role": "user", "content": list(items) + [{"type": "text", "text": prompt}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v7", "v8"], required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--assets", type=Path, default=Path("correctness_mm_extended/assets"))
    args = ap.parse_args()
    base = args.base.rstrip("/")
    out = args.out or Path("correctness_mm_extended") / args.version
    out.mkdir(parents=True, exist_ok=False)
    args.assets.mkdir(parents=True, exist_ok=True)

    r = requests.get(base + "/health", timeout=30)
    r.raise_for_status()
    r = requests.get(base + "/v1/models", timeout=30)
    r.raise_for_status()
    model = r.json()["data"][0]["id"]
    info = get_info(base)
    save(out / "server_info_before.json", info)
    if info.get("enable_multimodal") is not True:
        raise RuntimeError("Multimodal is not enabled")
    algo = info.get("speculative_algorithm")
    if args.version == "v8":
        if algo not in ("NEXTN", "EAGLE") or tuple(
            info.get(k) for k in ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
        ) != (2, 1, 3):
            raise RuntimeError("Not the expected V8 NEXTN 2/1/3 configuration")
    elif algo not in (None, "NONE"):
        raise RuntimeError("V7 baseline unexpectedly has speculative decoding enabled")
    print("MODEL:", model, "VERSION:", args.version, "SPEC:", algo, flush=True)

    videos = {}
    manifest = {}
    for name, colors in [("video_red_blue", "红蓝"), ("video_blue_red", "蓝红")]:
        videos[name], manifest[name] = video_item(args.assets, name, colors)
    save(out / "video_sha256.json", manifest)

    rows = []

    def request(name, group, messages, expected, image_min=0, video_min=0, max_tokens=256, gate=None):
        payload = {"model": model, "messages": messages, "temperature": 0,
                   "max_tokens": max_tokens, "stream": False}
        row = {"case": name, "group": group, "expected": expected, "payload": payload,
               "image_min": image_min, "video_min": video_min}
        if gate is not None:
            gate.wait(timeout=30)
        start = time.perf_counter()
        row["start_monotonic"] = start
        row["start_unix"] = time.time()
        try:
            r = requests.post(base + "/v1/chat/completions", json=payload, timeout=360)
            row["http_status"] = r.status_code
            row["raw_body"] = r.text
            if r.ok:
                data = r.json()
                choice = data["choices"][0]
                raw = choice["message"].get("content") or ""
                final = final_answer(raw)
                usage = data.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                im = details.get("image_tokens")
                vi = details.get("video_tokens")
                media_ok = ((not image_min or isinstance(im, int) and im >= image_min)
                            and (not video_min or isinstance(vi, int) and vi >= video_min))
                row.update(response=data, text=raw, final_answer=final,
                           finish_reason=choice.get("finish_reason"), usage=usage,
                           image_tokens=im, video_tokens=vi,
                           semantic_pass=normalize(final) == normalize(expected),
                           media_pass=media_ok)
                row["ok"] = (r.status_code == 200 and row["semantic_pass"]
                             and media_ok and row["finish_reason"] == "stop")
            else:
                row["ok"] = False
        except Exception as exc:
            row.update(ok=False, error=repr(exc))
        row["elapsed"] = time.perf_counter() - start
        return row

    def record(row):
        rows.append(row)
        save(out / "results.json", rows)
        print(row["group"], row["case"], "PASS" if row["ok"] else "FAIL",
              "HTTP", row.get("http_status"), "finish", row.get("finish_reason"),
              "image", row.get("image_tokens"), "video", row.get("video_tokens"),
              "answer", repr(row.get("final_answer")),
              "error", row.get("error", ""), flush=True)
        if row.get("http_status") not in (None, 200):
            print("HTTP_BODY:", row.get("raw_body", "")[:2000], flush=True)
        return row

    # Two directions, same video assets for both versions.
    for name, expected in [("video_red_blue", "红蓝"), ("video_blue_red", "蓝红")]:
        record(request(name, "video", [
            message("请按时间顺序回答视频前半段和后半段的主要颜色，只输出两个颜色名称，用顿号分隔。",
                    [videos[name]])
        ], expected, video_min=1, max_tokens=768))

    # Do not leak the colors through assistant history: first two replies must be neutral.
    for name, colors in [("rb", "红蓝"), ("br", "蓝红")]:
        history = []
        for i, color in enumerate(colors, 1):
            history.append(message("请记住这张图片，不要描述它，只回复：收到。", [image_item(color)]))
            result = record(request(f"{name}_turn{i}", "multiturn", list(history),
                                    "收到", image_min=64*i, max_tokens=512))
            # Keep actual final assistant reply; a wrong/failed turn is independently recorded.
            history.append({"role": "assistant", "content": result.get("final_answer") or ""})
        history.append(message("按发送顺序回忆前面两张图片的主要颜色，只输出两个颜色名称，用顿号分隔。"))
        record(request(f"{name}_recall", "multiturn", history, colors,
                       image_min=128, max_tokens=768))

    # Same four requests in serial, C2 and C4; two C4 waves.
    cases = [
        ("red", [message("图片是什么颜色？只回答颜色名称。", [image_item("红")])], "红", 64),
        ("blue", [message("图片是什么颜色？只回答颜色名称。", [image_item("蓝")])], "蓝", 64),
        ("dual_br", [message("按顺序回答两张图片的颜色，只输出两个颜色名称，用顿号分隔。",
                              [image_item("蓝"), image_item("红")])], "蓝红", 128),
        ("text", [message("17加25等于多少？只回答数字。")], "42", 0),
    ]
    serial = {}
    for name, messages, expected, n in cases:
        serial[name] = record(request(name, "serial", messages, expected, image_min=n))

    for concurrency, waves in [(2, [cases[:2], cases[2:]]), (4, [cases, cases])]:
        for i, wave in enumerate(waves, 1):
            gate = threading.Barrier(len(wave))
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [
                    (name, pool.submit(request, f"{name}_wave{i}", f"c{concurrency}",
                                       messages, expected, n, gate=gate))
                    for name, messages, expected, n in wave
                ]
                for name, future in futures:
                    row = future.result()
                    row["serial_case"] = name
                    row["serial_final_equal"] = row.get("final_answer") == serial[name].get("final_answer")
                    row["serial_full_text_equal"] = row.get("text") == serial[name].get("text")
                    record(row)

    try:
        save(out / "server_info_after.json", get_info(base))
    except Exception as exc:
        save(out / "server_info_after_error.json", {"error": repr(exc)})

    groups = {}
    for row in rows:
        g = groups.setdefault(row["group"], {"passed": 0, "total": 0})
        g["total"] += 1
        g["passed"] += int(row["ok"])
    summary = {"version": args.version, "groups": groups,
               "passed": sum(r["ok"] for r in rows), "total": len(rows),
               "all_pass": len(rows) == 24 and all(r["ok"] for r in rows),
               "concurrent_exact_final_matches": sum(
                   r.get("serial_final_equal", False) and r["ok"] for r in rows),
               "concurrent_exact_full_text_matches": sum(
                   r.get("serial_full_text_equal", False) and r["ok"] for r in rows)}
    save(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("MM_EXTENDED_PASS=" + str(summary["all_pass"]), flush=True)
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
