import json
import urllib.request as http
req = http.Request("http://127.0.0.1:30000/generate",
    json.dumps({"text":"1 + 1 =", "sampling_params":{"temperature":0,"max_new_tokens":16}}).encode(),
    {"Content-Type":"application/json"})
with http.build_opener(http.ProxyHandler({})).open(req, timeout=120) as response:
    result=json.load(response)
if not isinstance(result.get("text"),str) or not result["text"].strip():
    raise SystemExit("Empty generation")
print(result["text"])
