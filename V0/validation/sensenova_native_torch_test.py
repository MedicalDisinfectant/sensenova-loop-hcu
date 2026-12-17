import json
import os
import time
from pathlib import Path

import torch
import transformers

from transformers import AutoTokenizer
from transformers.dynamic_module_utils import (
    get_class_from_dynamic_module,
)

MODEL = os.environ["MODEL_PATH"]
DEVICE = "cuda:0"

print("========== ENVIRONMENT ==========", flush=True)
print("TORCH:", torch.__version__)
print("TRANSFORMERS:", transformers.__version__)
print("HIP:", torch.version.hip)

assert torch.cuda.is_available(), "HCU unavailable"

print("DEVICE:", torch.cuda.get_device_name(0))

cfg = json.loads(
    (Path(MODEL) / "config.json").read_text()
)

print("MODEL_TYPE:", cfg.get("model_type"))
print("AUTO_MAP:", cfg.get("auto_map"))

assert cfg.get("model_type") == "sensenova_loop"

print("========== LOAD ORIGINAL MODEL CLASS ==========",
      flush=True)

ModelClass = get_class_from_dynamic_module(
    "modeling_sensenova_loop."
    "SenseNovaLoopForConditionalGeneration",
    MODEL,
    local_files_only=True,
)

print("MODEL_CLASS:", ModelClass)

print("========== LOAD TOKENIZER ==========",
      flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    trust_remote_code=True,
    local_files_only=True,
)

print("========== LOAD BF16 MODEL ==========",
      flush=True)

model = ModelClass.from_pretrained(
    MODEL,
    torch_dtype=torch.bfloat16,
    device_map=DEVICE,
    low_cpu_mem_usage=True,
    local_files_only=True,
    attn_implementation="eager",
)

model.eval()

torch.cuda.synchronize()

print("MODEL_LOADED", flush=True)
print(
    "ALLOCATED_GIB:",
    round(torch.cuda.memory_allocated() / 1024**3, 3)
)

prompt = "请计算 1 + 1，只回答结果。"

text = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(
    text,
    return_tensors="pt",
).to(DEVICE)

print("INPUT_TOKENS:", inputs["input_ids"].shape[1])

print("========== GENERATE ==========", flush=True)

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start = time.perf_counter()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

generated = output[
    0, inputs["input_ids"].shape[1]:
]

answer = tokenizer.decode(
    generated,
    skip_special_tokens=False,
)

final = tokenizer.decode(
    generated,
    skip_special_tokens=True,
).split("</think>")[-1].strip()

print("========== RESULT ==========")
print("RAW_OUTPUT:", repr(answer))
print("FINAL_ANSWER:", repr(final))
print("GENERATED_TOKENS:", generated.numel())
print("ELAPSED_SECONDS:", round(elapsed, 3))
print(
    "PEAK_ALLOCATED_GIB:",
    round(
        torch.cuda.max_memory_allocated() / 1024**3,
        3
    )
)

if final.strip("。！.! ") != "2":
    raise SystemExit("NATIVE_TORCH_ANSWER_CHECK_FAIL")

print("NATIVE_TORCH_INFERENCE_PASS")
