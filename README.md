# Qwen4-35B-A3B: ISTA GSQ-RCO IQ3_XXS + German language fix, merged for Strata

Qwen4-35B-A3B tends to mix languages in German answers: English words, Chinese characters, odd non-words. Two
community LoRAs fix most of it. ISTA-DASLab's GSQ-RCO quantizations make the model small enough for a 16 GB GPU.
This repository shows how we combined the two for [Strata](https://github.com/Niko1221/Strata) (which cannot load
LoRAs at runtime), what it costs in speed, and what does **not** work.

Short version, measured on one RTX 4080 (16 GB) under WSL2, Strata release 0.2.29:

| Build | Decode, warm (tok/s) | Prefill 30k (tok/s) | Experts in RAM | German fix |
|---|---:|---:|---:|---|
| Unsloth UD-Q4_K_XL + fix (merged, Q8_0) | 101–111 | 2,894 | 19.9 GiB | kept |
| **ISTA IQ3_XXS + fix (merged, Q8_0)** | **132–143** | **3,613** | **11.3 GiB** | **kept** (delta corr. 0.52) |
| ISTA IQ3_XXS + fix, merged tensors re-quantized to Q6_K | 146–154 | 3,711 | 11.3 GiB | delta corr. 0.18; no leak in 6 answers (too few to tell) |
| ISTA IQ3_XXS + fix, merged tensors back to their original types | 160–161 | 3,745 | 11.3 GiB | delta corr. 0.06; English back in 2 of 6 answers |
| ISTA IQ3_XXS, no fix | 166–168 | 3,660 | 11.3 GiB | n/a |

"Delta corr." is how well the stored change matches the intended one; see [Why Q8_0](#why-q8_0-and-not-smaller).

**Update 2026-12-11:** we trained our own Austrian-German LoRA ("r1") as a replacement for Max77788990's and run it
with LPFchan's v3.1 on our own server since 2026-12-11; see [Own LoRA r1](#own-lora-r1). Everything above and below this
note is unchanged and refers to Max77788990's LoRA.

So with Strata on a 16 GB card, the ISTA quant plus the merged fix is **faster than** the Q4 build we ran before and
needs 8.6 GiB less RAM. The fix costs 15–20 % decode against ISTA without it (142.6 vs 168.0 and 132.4 vs 166.0
tok/s). The server log also shows fewer experts in the GPU cache with the fix (6,290 instead of 6,906); we did not
separate the causes. Max77788990 reports about −7 % for IQ3_S on his machine.

## What we merged

- Base: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
  `IQ3_XXS` (3.25 bpw per the model card) plus the `ngram-Q8_0` table, and `mmproj-Qwen4-35B-A3B-BF16.gguf` for images.
- [Max77788990/Qwen4-35B-A3B-German-Fix-LoRA](https://huggingface.co/Max77788990/Qwen4-35B-A3B-German-Fix-LoRA),
  round-2 release: attention-only LoRA, rank 16, trained on German preference pairs.
  `Qwen4-35B-A3B-DE-LoRA-f16.gguf`, sha256 `418338f44238fd60d0e353a3a3b4b35d36b63b37cd27c0b9a619df524717cefe`.
- [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
  **v3.1** (HF revision `837e02a1`, 2026-12-06), output layer.
  `qwen4-35b-a3b-multilingual-fix.gguf`, sha256 `07c52edfee69cc9b1bfadab5ed9a1ec11a4286dc312ef7392f7068256bbe8320`.
  The current v3.2 (sha256 `b126f7b3…`, 2026-12-08, changes zh-Hant) was **not tested**.

All three and the base model are Apache-2.0.

## How (Strata release 0.2.29, Linux/WSL)

`<strata>` below is the folder into which you unpacked Strata's terminal package
(`strata-control-0.1.77-linux-x86_64.tar.gz` from the 0.2.29 release); it holds `bin/`, `python/` and `tools/`. In a
source checkout of Strata the same tools are under `terminal/tools`.

1. Split the ISTA GGUF into Strata's trunk view: `<strata>/tools/qwen4_split_gguf.py`.
2. Merge both adapters into a copy of the trunk with `scripts/merge_lora_strata.py` (Max77788990's script, with an
   added `--target` option; keep the default `q8_0`):

   ```
   PYTHONPATH=<strata> <strata>/python/bin/python3.12 scripts/merge_lora_strata.py \
     --strata-tools <strata>/tools --trunk <trunk40.gguf> --out <fix>/trunk40.gguf \
     --lora Qwen4-35B-A3B-DE-LoRA-f16.gguf --lora qwen4-35b-a3b-multilingual-fix.gguf --verify
   ```
   `--verify` must print `VERIFY OK` (830 untouched tensors byte-identical, 191 merged). With the two adapter files
   above, the merged trunk has sha256 `b6f3f31fcf3fad178a4b53b6da9b28483d5279acf6ffa5d4395c3ae48015ca6c`, byte for
   byte the trunk we run in production.
3. Rebuild the pack from the merged trunk:
   `<strata>/tools/iq_pack.py --gguf <fix>/trunk40.gguf --out <pack> --compat-bf16`.
   Without `--compat-bf16` it stops, because ISTA stores the `hc_*` projections as Q8_0.
4. Point a copy of your run config at the new trunk (`--native`, `--native-dense-gguf`, `vision.model`), the new pack
   (`--pack`, `tokenizer`), and keep `--ple-gguf` on the **second** shard of the ISTA download (the n-gram table);
   with the first shard Strata does not find the table. Use a separate data directory for the fixed build.

Merge: about 11 minutes on CPU, about 20 with `--verify`; pack: under a minute.

## Why Q8_0 and not smaller

The merge changes 191 tensors: 190 from the German LoRA and `output.weight` from the multilingual fix. 80 of the
German LoRA's tensors (`ssm_alpha`, `ssm_beta`, `attn_k`, `attn_v`) are BF16 and stay BF16. The other 111 — 110
attention/SSM tensors (`attn_qkv`, `attn_gate`, `ssm_out` in 30 layers, `attn_q`, `attn_output` in 10) plus
`output.weight` — are stored as IQ4_XS, Q4_K, Q5_K or Q6_K in the ISTA file; the merge script writes them as Q8_0
(+642 MiB).

The German LoRA's change is tiny (median 0.3 % of the weight). Even at Q8_0 the rounding error is about as large as
the change (median ratio 1.2), but the stored change still follows the intended one; at lower types it follows it
much less. The multilingual fix's change to `output.weight` is large (about 33 % of the weight, rms) and survives
Q8_0 almost exactly (delta correlation 0.9998). The script's `--verify` reports, over all 191 changed tensors:

| `--target` | delta correlation (median) | rounding error / delta (median) | German answers (6 prompts, one answer each) |
|---|---:|---:|---|
| `q8_0` (default) | 0.52 | 1.2 | no foreign script, no English insertions |
| `q6_k` | 0.18 | 4.5 | no foreign script or English either; too few answers to tell it from `q8_0` |
| `orig` | 0.06 | 5.8 | English insertions return in 2 of 6 ("Those ohne Flexibilität", "Transformers", "shift'en") |

`q6_k` and `orig` re-quantize with llama.cpp's stock quantizer (`ggml_quantize_chunk`, no importance matrix), not
with GSQ, so double rounding of the GSQ weights is a second possible cause that we did not separate. They need
`--libggml <path to libggml-base.so>` (any recent llama.cpp/ggml build), because gguf-py cannot write K-quants.

## German quality

### langleak-bench, ranked tier (15 languages, 180 answers, thinking off)

[langleak-bench](https://github.com/baguvics/langleak-bench) 0.3.2. langleak-bench recognises Strata and sends the
same request as for llama.cpp (temperature 0.7, top-p 0.8, top-k 20, min-p 0, thinking off), so the rows are
comparable to its published Qwen4 rows. Raw answers and the benchmark's own reports: `results/langleak/`.

| Build | Script-level, wrong language or broken | Plus foreign words | German, by detector | German, by reading (12 answers) |
|---|---:|---:|---:|---|
| ISTA IQ3_XXS, no fix | 57 | 92 | 1 | 3 with English ("werdenmuch", "Moreover", "controlled Explosionen") |
| ISTA IQ3_XXS + fix (Q8_0) | 13 | 28 | 0 | 1 with English ("ein single Knopf") |
| Unsloth UD-Q4_K_XL + fix | 11 | 34 | 0 | 0 |

The first two columns use the benchmark's own column names (`script` and `words` in `summary.json`); its third
column, the thread rule, gives 92 / 28 / 35.

The detector misses English glued onto German words ("werdenmuch", "Verbrauchsprofileallow"); we read every German
answer, and German non-words ("Koffininhaltige", "Auf-und-Babewegung") remain in all builds.

Inside the raw files the builds carry our working names: `ista-ohnefix` = ISTA no fix, `ista-fix-q8` = ISTA + fix
(Q8_0), `alt-q4kxl-fix` = Unsloth UD-Q4_K_XL + fix. `Strata 0.1.77` in `summary.json` is the version the server
reports (the terminal package of release 0.2.29).

### 29 German prompts × 2 runs (thinking on, xhigh, vendor sampling)

Grammar, open writing, trick questions and four Austrian-law cases; three prompts are English on purpose. The 29
prompts come from our internal model test set and are **not published**, to keep that set uncontaminated; so are
the answers. `scripts/german_check.py` runs any prompt file of the same form. Every answer was read; notes with
quoted snippets in `results/german29-reading-notes.md`.

| Build | answers with Chinese | German answers with English insertions | German non-words |
|---|---:|---:|---|
| ISTA IQ3_XXS, no fix | 7 / 58 | 17 / 52 | many ("Rungsbeginn", "Bittwunde", "Todsurkunde") |
| ISTA IQ3_XXS + fix (Q8_0) | 0 / 58 | 3 / 52 | fewer ("Kurillage", "einkommensschwedisch") |
| Unsloth UD-Q4_K_XL + fix | 0 / 58 | 2 / 52 (4 with borderline cases) | more than ISTA + fix ("unbeaufwachtes", "Laborkästenchen") |

The fix changes the language, not the knowledge: legal citations are often wrong in all builds (e.g. § 1319 instead
of § 1320 ABGB for a dog bite), and both ISTA builds miss the trick in "may a man marry his widow's sister?" (the Q4
build gets it in both runs).

Earlier six-prompt check (six of the same internal prompts, one answer each, not published): without the fix we saw
English insertions ("AngelegenheitFurther", "consumers"), Chinese ("Kurz答案") and Russian ("реально"); with the
Q8_0 fix none of these, a few non-words ("Spargusspotenzial"), and in an Austrian consumer-law answer the right
result with a wrong statute name.

## Own LoRA r1

Max77788990's LoRA removed most leaks, but not all, so we built our own
with the same recipe (rank 16, the same nine attention/linear-attention targets, ORPO with the preference term
restricted to the corrected spans): 944 preference pairs from Qwen4-35B-A3B's own German answers, corrected by
AI agents, with a focus on Austrian standard German. Model card, files and training details:
[habnix/Qwen4-35B-A3B-Austrian-German-Fix-LoRA](https://huggingface.co/habnix/Qwen4-35B-A3B-Austrian-German-Fix-LoRA).

Why: against the unpatched ISTA IQ3_XXS on this card, r1 + LPF v3.1 brings langleak from 57 / 92 / 92 down to
6 / 15 / 18, and in the 29 German prompts × 2 answers with Chinese characters from 7 to 0 and German answers with
English insertions from 17 to 2 of 52 (Max77788990 + LPF: 13 / 28 / 28, 0 and 3). It is aimed at Austrian standard
German through its training data (as far as we know the only public fix for this model with that focus; Austrian usage in its answers was not measured), runs on the same 16 GB setup, and
decoded 12 % faster than the Max77788990 build in a back-to-back run (cause not established). We publish it to give
something back to the projects this repo builds on; Cold-ServeLabs' Ungarbled-v2 + LPF is on par and covers more
languages.

To use it here, swap the German file in step 2 of [How](#how-strata-release-0229-linuxwsl) and keep LPFchan's v3.1:

```
PYTHONPATH=<strata> <strata>/python/bin/python3.12 scripts/merge_lora_strata.py \
  --strata-tools <strata>/tools --trunk <trunk40.gguf> --out <r1>/trunk40.gguf \
  --lora Qwen4-35B-A3B-Austrian-German-Fix-r1-LoRA-f16.gguf --lora qwen4-35b-a3b-multilingual-fix.gguf --verify
```

`VERIFY OK` with 830 untouched and 191 merged tensors, as before (delta correlation median 0.51). The trunk we run
has sha256 `d27f48c13b27b9c59c9c669151dfaed03a0451ecf27192a108be67a2a89f8c7a`. We merged it with Max77788990's
original script. The modified copy here, with its default `--target q8_0`, should produce the same file byte for byte
(checked for the Max77788990 build, not re-checked for r1). No script changes are needed: the GGUF has the same tensor names and shapes
as Max77788990's file.

Same machine, engine and benchmarks as above (langleak-bench 0.3.2 ranked, 180 answers; lower is better):

| Build (ISTA IQ3_XXS, merged as above, + LPF v3.1) | Script-level, wrong language or broken | Plus foreign words | Thread rule |
|---|---:|---:|---:|
| + Max77788990's LoRA (the build above) | 13 | 28 | 28 |
| **+ r1** | **6** | **15** | **18** |
| Cold-ServeLabs' Ungarbled-v2 IQ3_XXS build¹, + LPF v3.1 (for comparison) | 4 | 15 | 17 |

¹ It stores its 311 merged tensors as F16, which Strata's native path does not accept; we re-encoded them with the
same rule as our merge (230 → Q8_0, 80 → BF16), so this is not the file exactly as published. Without LPF it scored
33 / 52 / 53, mostly in non-Latin languages that Ungarbled-v2 (German, French, Japanese, Polish) does not target.

Raw answers and reports: `results/langleak/ista-IQ3_XXS+r1+lpf-q8_0/` and
`results/langleak/ungarbled2-IQ3_XXS+lpf-q8_0/` (working names inside the files: `ista-r1`, `ista-ungarbled2-lpf`).
Against Max77788990's LoRA the "plus foreign words" column is
8.3 % vs 15.6 % (95 % intervals 4.7–13.4 and 10.6–21.7, Fisher p = 0.050); against Ungarbled-v2 + LPF there is no
difference. A larger run on an H200 (BF16, vLLM, 6 seeds, 540 answers each) put r1 + LPF slightly ahead of
Ungarbled-v2 + LPF, but not significantly; the model card has those numbers.

The 29 German prompts × 2 (all answers read): no foreign script, English insertions in 2 of 52 German answers plus 3
borderline cases (Max77788990: 3), grammar 15 of 18 (same), trick questions 4 of 6 (same), and no sign of stilted or
shortened text. German non-words and invented legal citations remain, as with every build here.

Speed (clean back-to-back run on the RTX 4080, same Strata engine and settings, each build twice in the order
Max–r1–Ungarbled–Ungarbled–r1–Max, no other compute process on the card): over a fixed set of 10 German prompts with
thinking, r1 + LPF decoded 152.8 tok/s against 136.1 for Max77788990 + LPF (+12 %; 12.5 vs 13.9 ms per MTP round,
draft acceptance 65.7 vs 63.6 %); Ungarbled-v2 + LPF, for reference only, 143.4. In the short three-prompt test the
first answer after a start varies too much (79–137 tok/s) to separate the builds; without it they are level (148 vs 144).

Two further training rounds with about 13 times the data did **not** work (repetition loops at the same learning
rate, and still in a poem prompt at half the learning rate); the model card describes them.

## Speed method

`scripts/bench_speed.py`: each build started fresh, same prompts, temperature 0, thinking off; three 800-token
answers (the first is the cold expert cache, so the table shows the 2nd and 3rd) and prefill of 7.4k and 29.6k tokens.
Raw rows: `results/speed-rtx4080-20261210.jsonl`. One machine, one run per build: treat differences under ~5 % as noise.

Notes on the raw files: `vram_mib` was added by our run script (`nvidia-smi` after the run), not by `bench_speed.py`.
`wall_s` there and `secs` in the langleak answers are client wall-clock times under WSL2; the clock jumps, so they
can be wrong, even negative. All speeds come from the server's own timings.

langleak's `REPORT.md` also has a generation-speed table (median 123.1 tok/s without the fix, 128.2 with it, 95.4 for
Unsloth). It measures other, mostly shorter answers at temperature 0.7, so it is not a comparison of the builds; use
the table above for that.

Hardware: RTX 4080 16 GB, WSL2 with 108 GB RAM, Strata release 0.2.29 (terminal 0.1.77, engine 0.1.73 for CUDA
13.0), `--kv int8`, `--spec 2`, MTP drafter on, `--max-context 262144`.

## Limits

- One GPU, one engine. llama.cpp users do not need any of this: `--lora a.gguf,b.gguf` works at runtime (as
  documented on Max77788990's card; we did not test that path).
- The German checks are small; they show that foreign script and English insertions disappear, not that the
  model's German is flawless. It is not.

## Credits and license

German-Fix LoRA and merge script by Max77788990 (Apache-2.0; the script is modified here, see its header).
Multilingual fix by LPFchan (Apache-2.0). Quantization by ISTA-DASLab (GSQ, RCO; Apache-2.0). Ungarbled-v2 by
Cold-ServeLabs (Apache-2.0), used for comparison only. Our own LoRA r1: see its model card (Apache-2.0).
[langleak-bench](https://github.com/baguvics/langleak-bench) by baguvics (Apache-2.0); `results/langleak/` holds its
prompts, reports and summaries for our runs. Strata by Niko1221 (MIT). Measurements and this write-up: Christian
Haberl, with AI agents doing the measuring and writing. Apache-2.0, see `LICENSE`.
