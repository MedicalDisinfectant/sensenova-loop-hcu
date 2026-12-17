import math
import os
import requests

url = os.environ.get("BASE_URL", "http://127.0.0.1:" + os.environ.get("PORT", "30000")).rstrip("/") + "/generate"

ids = [
    96220, 97792, 220, 16, 478, 220,
    16, 3709, 96227, 97913, 97989, 1710,
]

outputs = []

for i in range(3):
    r = requests.post(
        url,
        json={
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 2,
            },
            "return_logprob": True,
        },
        timeout=120,
    )

    r.raise_for_status()
    data = r.json()

    output = data["output_ids"]
    probs = data.get("meta_info", {}).get(
        "output_token_logprobs"
    ) or []

    bad_probs = sum(
        1 for p in probs
        if p and (
            p[0] is None
            or not isinstance(p[0], (int, float))
            or not math.isfinite(p[0])
        )
    )

    print("REQUEST", i + 1, output,
          "INVALID_LOGPROBS", bad_probs)

    assert bad_probs == 0
    outputs.append(output)

assert outputs[0] == outputs[1] == outputs[2]

print("THREE_REQUESTS_IDENTICAL: True")
print("MATCH_PREVIOUS_BASELINE:", outputs[0] == [271, 17])
print("SENSENOVA_RESTORE_SMOKE_TEST_PASS")
