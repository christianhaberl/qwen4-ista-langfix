#!/usr/bin/env python3
"""bench_speed.py - decode and prefill speed of an OpenAI-compatible server (Strata reports `timings`).

Same prompts for every build: three 800-token answers (temperature 0, thinking off) and two prefill prompts
(~8k and ~30k tokens). Start the server fresh before each run; the first decode value is the cold expert cache.

    python bench_speed.py --url http://127.0.0.1:8749 --name ista-fix-q8_0 --filler <text file> >> speed.jsonl

The filler should be about 7.4k tokens long, so that the two prefill prompts match their names (the 30k prompt
repeats it four times); a short file such as LICENSE gives prefill prompts of only a few thousand tokens. The numbers
in this repository's README were measured with a German text of that length that is not part of the repository. Any
long text works; use the same file for every build you compare.

wall_s is the client's wall-clock time; under WSL2 the clock can jump, so it may be wrong (even negative). The speeds
come from the server's own timings.
"""
import argparse, json, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--filler", required=True, help="text file for the prefill prompts")
a = ap.parse_args()
U = a.url.rstrip("/") + "/v1/chat/completions"

def q(prompt, n):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": n,
                       "temperature": 0, "reasoning_effort": "none", "enable_thinking": False}).encode()
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(U, body, {"Content-Type": "application/json"}),
                                          timeout=1800).read())
    tm = r.get("timings", {})
    return {"prompt_n": tm.get("prompt_n"), "prefill_tps": round(tm.get("prompt_per_second", 0), 1),
            "n": tm.get("predicted_n"), "decode_tps": round(tm.get("predicted_per_second", 0), 1),
            "wall_s": round(time.time() - t, 1)}

filler = open(a.filler, encoding="utf-8").read()
res = {"name": a.name, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
res["warm"] = q("Sag kurz Hallo.", 16)
res["decode"] = [q(p, 800) for p in (
    "Schreibe einen ausführlichen Aufsatz über die Geschichte Wiens.",
    "Erkläre ausführlich, wie ein Wärmepumpensystem in einem Einfamilienhaus funktioniert.",
    "Write a detailed essay about the history of the printing press.")]
res["prefill_8k"] = q("Nenne in einem Satz das Thema:\n" + filler, 8)
res["prefill_30k"] = q("Fasse in einem Satz zusammen, worum es geht:\n" + "Abschnitt.\n".join([filler] * 4), 8)
print(json.dumps(res, ensure_ascii=False))
