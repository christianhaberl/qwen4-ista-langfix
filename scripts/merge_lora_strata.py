#!/usr/bin/env python3
r"""merge_lora_strata.py - bake llama.cpp LoRA adapters into a Strata Qwen4-35B-A3B trunk GGUF.

Strata cannot load LoRA adapters for Qwen4 at runtime, so the adapters are merged into a COPY of the trunk view
(`trunk.gguf`, written by Strata's tools/qwen4_split_gguf.py).  Afterwards the pack must be rebuilt from the
new trunk (tools/iq_pack.py), because Strata reads the BF16 attention projections from pack/dense.bin.

What it does
  * reads LoRA adapters in llama.cpp's GGUF form (general.type = adapter), any number, each with its own scale;
  * maps llama.cpp's merged tensors onto Strata's split ones with Strata's own row ranges
    (qwen4_split_gguf.merged_splits: attn_qkv_gate -> attn_qkv + attn_gate, ssm_beta_alpha -> ssm_beta + ssm_alpha);
  * W' = W + scale * alpha / rank * B @ A, exactly llama.cpp's runtime formula (llama_adapter_lora_weight::get_scale);
  * re-encodes every changed tensor:
        BF16/F16/F32                      -> same type
        quantized, engine reads it as BF16 from the pack (ssm_alpha/ssm_beta, ...) -> BF16 (no double rounding)
        any other quantized type          -> Q8_0 (Q8_0 stays Q8_0; K-/I-quants are upgraded, never re-quantized down)
  * copies every other tensor and all metadata byte for byte, and adds `general.merged_lora` (JSON) for provenance;
  * --verify: re-reads the output, checks every untouched tensor byte-identical to the input and reports the
    merge error of every changed tensor against W + delta in float32.

    python merge_lora_strata.py --strata-tools <strata>/tools --trunk models/q8/trunk.gguf \
        --out models/q8_de/trunk.gguf --lora de-lora-r2-f16.gguf:1.0 --lora multilingual-fix.gguf:1.0 --verify

Part of huggingface.co/Max77788990/Qwen4-35B-A3B-German-Fix-LoRA (07.12.2026).  Apache-2.0.

MODIFIED (2026-12-10, github.com/christianhaberl/qwen4-ista-langfix): adds --target {q8_0,q6_k,orig}, the type changed
quantized tensors are written in. q6_k and orig use ggml_quantize_chunk from a libggml-base shared library
(--libggml, llama.cpp's stock quantizer without importance matrix), because gguf-py cannot write K-/IQ4-quants.
Measured on ISTA-DASLab's GSQ-RCO IQ3_XXS: q8_0 preserves the merged change best (delta correlation median 0.52 vs
0.18 for q6_k and 0.06 for orig); see the README of that repository. Also: this docstring is a raw string (so --help
shows the example command as written), and <strata> means the folder of the unpacked Strata terminal package
(tools/ directly below it; terminal/tools in a source checkout).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

# K-/IQ4-quants through ggml_quantize_chunk (libggml-base), because gguf-py cannot write them
import ctypes as _ct
GGML_ID = {"Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_XS": 23}
_LIB = None
LIBGGML = "libggml-base.so"  # set from --libggml
def ggml_quant(V, typ):
    global _LIB
    if _LIB is None:
        _LIB = _ct.CDLL(LIBGGML)
        _LIB.ggml_quantize_chunk.restype = _ct.c_size_t
        _LIB.ggml_quantize_chunk.argtypes = [_ct.c_int, _ct.c_void_p, _ct.c_void_p, _ct.c_int64, _ct.c_int64, _ct.c_int64, _ct.c_void_p]
        _LIB.ggml_row_size.restype = _ct.c_size_t
        _LIB.ggml_row_size.argtypes = [_ct.c_int, _ct.c_int64]
        _LIB.ggml_quantize_init.argtypes = [_ct.c_int]
    tid = GGML_ID[typ]
    _LIB.ggml_quantize_init(tid)
    V = np.ascontiguousarray(V, dtype=np.float32)
    rows, n = V.shape
    rs = _LIB.ggml_row_size(tid, n)
    out = np.zeros(rows * rs, np.uint8)
    got = _LIB.ggml_quantize_chunk(tid, V.ctypes.data, out.ctypes.data, 0, rows, n, None)
    assert got == rows * rs, (typ, got, rows * rs)
    return out.reshape(rows, rs)

FLOAT = {"F32", "F16", "BF16"}
BF16_FORM_FALLBACK = {"ssm_alpha.weight", "ssm_beta.weight", "hc_attn_down.weight", "hc_attn_up.weight",
                      "hc_attn_inject.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
                      "indexer.k_proj.weight", "indexer.q_proj.weight", "output_hc_down.weight", "output_hc_up.weight"}


def parse_lora_spec(spec: str):
    m = re.match(r"^(.*?)(?::([0-9]*\.?[0-9]+))?$", spec)   # 'C:\x\a.gguf:0.8' -> path, 0.8 (drive colon is safe)
    path, scale = m.group(1), float(m.group(2)) if m.group(2) else 1.0
    return Path(path), scale


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def dims(t):
    ne = [int(x) for x in t.shape]
    return ne[0], (ne[1] if len(ne) > 1 else 1)          # (n_in = ne0, n_out = ne1)


def to_f32(t, Q) -> np.ndarray:
    """A 2-D tensor as float32 (n_out, n_in)."""
    n_in, n_out = dims(t)
    tn = t.tensor_type.name
    raw = np.asarray(t.data)
    if tn == "F32":
        v = raw.view(np.float32) if raw.dtype == np.uint8 else raw.astype(np.float32)
    elif tn == "F16":
        v = (raw.view(np.float16) if raw.dtype == np.uint8 else raw).astype(np.float32)
    elif tn == "BF16":
        v = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        v = Q.dequantize(raw, t.tensor_type).astype(np.float32)
    return np.ascontiguousarray(v.reshape(n_out, n_in))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strata-tools", required=True, help="Strata's tools folder: <strata>/tools in the unpacked terminal package, terminal/tools in a source checkout")
    ap.add_argument("--trunk", required=True, help="input trunk.gguf (never modified)")
    ap.add_argument("--out", required=True, help="output trunk.gguf (must not exist)")
    ap.add_argument("--lora", action="append", required=True, help="adapter.gguf[:scale], repeatable")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--target", choices=["q8_0", "q6_k", "orig"], default="q8_0",
                    help="type of merged quantized tensors: q8_0 (default, preserves the merged change best), q6_k, or the original type")
    ap.add_argument("--libggml", default="libggml-base.so", help="path to libggml-base shared library (q6_k/orig only)")
    ap.add_argument("--dry-run", action="store_true", help="plan and check shapes only, write nothing")
    a = ap.parse_args()
    global LIBGGML
    LIBGGML = a.libggml

    tools = Path(a.strata_tools).resolve()
    sys.path.insert(0, str(tools))
    from _paths import gguf_lib                      # noqa: E402  Strata's reader/writer/quantizers
    from qwen4_split_gguf import merged_splits      # noqa: E402  the exact row ranges Strata's trunk uses
    g = gguf_lib()
    T, Q = g.GGMLQuantizationType, g.quants
    try:
        from iq_pack import form_of                  # noqa: E402  which tensors the engine reads as BF16
        def bf16_form(name):
            return form_of(name) == "BF16"
    except Exception:                                # pragma: no cover - older Strata
        def bf16_form(name):
            return re.sub(r"^blk\.\d+\.", "", name) in BF16_FORM_FALLBACK

    src, out = Path(a.trunk).resolve(), Path(a.out).resolve()
    if src == out:
        sys.exit("--out must differ from --trunk")
    if out.exists() and not a.dry_run:
        sys.exit(f"{out} exists; refusing to overwrite")

    t0 = time.time()
    r = g.GGUFReader(str(src))
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    if meta.get("general.architecture") != "qwen4exp":
        sys.exit("not a qwen4exp trunk: %r" % meta.get("general.architecture"))
    if any(t.name.endswith("attn_qkv_gate.weight") for t in r.tensors):
        sys.exit("this is llama.cpp's merged layout; pass Strata's trunk view (qwen4_split_gguf.py output)")
    tens = {t.name: t for t in r.tensors}
    splits = merged_splits(meta)

    # ---- plan: target tensor -> [(A (r,n_in), B rows (n_out,r), factor, label)]
    plan, adapters = {}, []
    for spec in a.lora:
        path, scale = parse_lora_spec(spec)
        ar = g.GGUFReader(str(path))
        am = {k: f.contents() for k, f in ar.fields.items() if not k.startswith("GGUF.")}
        if am.get("general.type") != "adapter" or am.get("adapter.type") != "lora":
            sys.exit(f"{path}: not a llama.cpp LoRA adapter")
        if am.get("general.architecture") != "qwen4exp":
            sys.exit(f"{path}: adapter for {am.get('general.architecture')!r}, not qwen4exp")
        alpha = float(am.get("adapter.lora.alpha", 0) or 0)
        at = {t.name: t for t in ar.tensors}
        bases = sorted({n[:-len(".lora_a")] for n in at if n.endswith(".lora_a")})
        if not bases or any(b + ".lora_b" not in at for b in bases):
            sys.exit(f"{path}: lora_a/lora_b pairs incomplete")
        info = {"file": path.name, "sha256": sha256(path), "scale": scale, "alpha": alpha, "targets": 0}
        for base in bases:
            A, B = to_f32(at[base + ".lora_a"], Q), to_f32(at[base + ".lora_b"], Q)   # (r,n_in), (n_out,r)
            rank = B.shape[1]
            if A.shape[0] != rank:
                sys.exit(f"{base}: rank mismatch A {A.shape} B {B.shape}")
            factor = scale * alpha / rank if alpha else scale        # llama.cpp get_scale()
            parts = splits.get(base) or [(base, 0, B.shape[0])]
            if sum(r1 - r0 for _, r0, r1 in parts) != B.shape[0]:
                sys.exit(f"{base}: B has {B.shape[0]} rows, split parts {parts}")
            for name, r0, r1 in parts:
                if name not in tens:
                    sys.exit(f"{path.name}: target {name} not in trunk")
                n_in, n_out = dims(tens[name])
                if (r1 - r0, A.shape[1]) != (n_out, n_in):
                    sys.exit(f"{name}: trunk ({n_out},{n_in}) vs adapter rows {r1 - r0} x cols {A.shape[1]}")
                plan.setdefault(name, []).append((A, np.ascontiguousarray(B[r0:r1]), factor, path.name))
                info["targets"] += 1
        adapters.append(info)
        print(f"adapter {path.name}: {len(bases)} LoRA pairs, alpha {alpha:g}, scale {scale:g} "
              f"-> {info['targets']} trunk tensors", flush=True)

    # ---- new tensors
    new, stats = {}, {}
    for name in [t.name for t in r.tensors if t.name in plan]:
        t = tens[name]
        tn = t.tensor_type.name
        W = to_f32(t, Q)
        D = np.zeros_like(W)
        for A, B, factor, _ in plan[name]:
            D += np.float32(factor) * (B @ A)
        V = W + D
        if not np.isfinite(V).all():
            sys.exit(f"{name}: non-finite values after merge")
        if tn in FLOAT:
            dst = tn
        elif bf16_form(name):
            dst = "BF16"
        else:
            dst = "Q8_0"
        if dst == "BF16":
            enc = Q.quantize(V, T.BF16)
        elif dst == "F16":
            enc = V.astype(np.float16).view(np.uint8)
        elif dst == "F32":
            enc = V.astype(np.float32).view(np.uint8)
        else:
            want = {"q8_0": "Q8_0", "q6_k": "Q6_K", "orig": tn}[a.target]
            if want in GGML_ID and want != "Q8_0" and V.shape[1] % 256 == 0:
                dst = want
                enc = ggml_quant(V, want)
            else:
                if V.shape[1] % 32:
                    sys.exit(f"{name}: n_in {V.shape[1]} not a multiple of 32 for Q8_0")
                enc = Q.quantize(V, T.Q8_0)
        new[name] = (np.ascontiguousarray(enc).reshape(V.shape[0], -1), getattr(T, dst))
        stats[name] = {"src_type": tn, "dst_type": dst, "shape": [V.shape[0], V.shape[1]],
                       "rms_w": float(np.sqrt(np.mean(W * W))), "rms_delta": float(np.sqrt(np.mean(D * D))),
                       "adapters": [p for *_, p in plan[name]]}
    changed_types = sum(1 for s in stats.values() if s["src_type"] != s["dst_type"])
    rel = [s["rms_delta"] / s["rms_w"] for s in stats.values() if s["rms_w"]]
    print(f"planned {len(new)} tensors ({changed_types} change type), delta/W rms median "
          f"{np.median(rel):.4f} max {max(rel):.4f}  [{time.time() - t0:.0f}s]", flush=True)
    if a.dry_run:
        for n, s in list(stats.items())[:6]:
            print("  ", n, s["src_type"], "->", s["dst_type"], s["shape"], "delta/W %.4f" % (s["rms_delta"] / s["rms_w"]))
        return 0

    # ---- write (metadata and untouched tensors byte for byte, like qwen4_split_gguf.py)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = g.GGUFWriter(str(out), arch="qwen4exp")
    w.data_alignment = r.alignment
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key == "general.merged_lora":
            continue
        vtype = g.GGUFValueType(f.types[0])
        subtype = g.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), vtype, subtype)
    w.add_key_value("general.merged_lora", json.dumps(
        [{k: v for k, v in ad.items() if k != "targets"} for ad in adapters]), g.GGUFValueType.STRING)
    for t in r.tensors:
        if t.name in new:
            data, qt = new[t.name]
            w.add_tensor(t.name, data, raw_dtype=qt)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({out.stat().st_size / 2**30:.2f} GiB)  [{time.time() - t0:.0f}s]", flush=True)

    report = {"tool": "merge_lora_strata.py", "trunk_in": str(src), "trunk_out": str(out),
              "adapters": adapters, "tensors": stats}
    if a.verify:
        o = g.GGUFReader(str(out))
        ot = {t.name: t for t in o.tensors}
        if [t.name for t in o.tensors] != [t.name for t in r.tensors]:
            sys.exit("VERIFY: tensor list differs")
        same = 0
        for t in r.tensors:
            u = ot[t.name]
            if t.name in new:
                V = to_f32(tens[t.name], Q)
                for A, B, factor, _ in plan[t.name]:
                    V += np.float32(factor) * (B @ A)
                got = to_f32(u, Q)
                err = got - V
                d_got = got - to_f32(tens[t.name], Q)
                d_exp = V - to_f32(tens[t.name], Q)
                s = stats[t.name]
                s["max_abs_err"] = float(np.abs(err).max())
                s["rms_err"] = float(np.sqrt(np.mean(err * err)))
                s["delta_corr"] = float(np.corrcoef(d_got.ravel(), d_exp.ravel())[0, 1])
                if u.tensor_type.name != s["dst_type"]:
                    sys.exit(f"VERIFY: {t.name} type {u.tensor_type.name} != {s['dst_type']}")
                continue
            if u.tensor_type != t.tensor_type or [int(x) for x in u.shape] != [int(x) for x in t.shape]:
                sys.exit(f"VERIFY: {t.name} type/shape changed")
            x = np.asarray(t.data).reshape(-1).view(np.uint8)
            y = np.asarray(u.data).reshape(-1).view(np.uint8)
            if x.size != y.size:
                sys.exit(f"VERIFY: {t.name} size differs")
            step = 1 << 26
            for i in range(0, x.size, step):
                if not np.array_equal(x[i:i + step], y[i:i + step]):
                    sys.exit(f"VERIFY: {t.name} bytes differ")
            same += 1
        corr = [s["delta_corr"] for s in stats.values()]
        ratio = [s["rms_err"] / s["rms_delta"] for s in stats.values() if s["rms_delta"]]
        report["verify"] = {"untouched_identical": same, "changed": len(new),
                            "delta_corr_min": float(min(corr)), "delta_corr_median": float(np.median(corr)),
                            "err_over_delta_median": float(np.median(ratio)), "err_over_delta_max": float(max(ratio))}
        print("VERIFY OK: %d untouched tensors byte-identical; %d merged, delta correlation min %.4f median %.4f, "
              "rounding error / delta median %.3f max %.3f  [%.0fs]" % (
                  same, len(new), min(corr), np.median(corr), np.median(ratio), max(ratio), time.time() - t0),
              flush=True)
    Path(str(out) + ".merge.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
