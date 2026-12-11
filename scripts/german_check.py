#!/usr/bin/env python3
"""german_check.py - ask every prompt of a prompt file twice, with the model vendor's sampling
(temperature 1.0, top_p 0.95, top_k 20, min_p 0) and thinking on (reasoning_effort xhigh). Resumable.

    python german_check.py --url http://127.0.0.1:8749 --prompts my-prompts.json --out answers-ista-fix-q8_0.jsonl

The prompt file is a JSON list of objects with "id" and "prompt", e.g. [{"id": "o1", "prompt": "Schreib ..."}].
The 29 prompts behind the README come from our internal model test set and are not published, to keep that set
uncontaminated; use your own. Our answers were judged by reading every one of them (foreign script, English
insertions, non-words, legal citations); no automatic score is computed here.
"""
import argparse, json, os, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--prompts", required=True, help='JSON list of {"id": ..., "prompt": ...}')
ap.add_argument("--runs", type=int, default=2)
a = ap.parse_args()
U = a.url.rstrip("/") + "/v1/chat/completions"
prompts = json.load(open(a.prompts, encoding="utf-8"))
done = set()
if os.path.exists(a.out):
    done = {(json.loads(l)["id"], json.loads(l)["run"]) for l in open(a.out, encoding="utf-8")}
with open(a.out, "a", encoding="utf-8") as out:
    for run in range(1, a.runs + 1):
        for p in prompts:
            if (p["id"], run) in done:
                continue
            body = json.dumps({"messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": 245760,
                               "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0,
                               "reasoning_effort": "xhigh"}).encode()
            t = time.time()
            r = json.loads(urllib.request.urlopen(urllib.request.Request(U, body, {"Content-Type": "application/json"}),
                                                  timeout=7200).read())
            out.write(json.dumps({"id": p["id"], "run": run, "s": round(time.time() - t, 1),
                                  "n": r.get("timings", {}).get("predicted_n"),
                                  "finish": r["choices"][0]["finish_reason"],
                                  "answer": r["choices"][0]["message"].get("content")}, ensure_ascii=False) + "\n")
            out.flush()
