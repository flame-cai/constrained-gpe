"""Step 3: build a GC+BPE tokenizer at a given (K, M).

Procedure:
  1. Read the master GC freq table (built by ``build_corpus_cache.py``).
  2. Select the top-K GCs and the char-fallback alphabet.
  3. Build a fresh PUA mapping over (top-K GCs ∪ chars).
  4. Re-encode the master PUA corpus through that mapping, decomposing
     non-top-K GCs into character sequences.
  5. Train M BPE merges on the re-encoded PUA corpus using HF tokenizers.
  6. Map merges back to GC space; write vocab.json + merges.txt + config.

Setting K ≥ (master vocab size) keeps every GC atomic and turns this into
a plain "BPE on top of the full GC alphabet" tokenizer (no rare-GC
char-decomposition); M then controls how many multi-GC merges are added
on top of the GC base.

Re-encoded PUA caches are stored at
  experiment1/_cache/pua_K<K>_wb.txt
("wb" = word-boundary-separated: a space follows every word-final GC so
the BPE trainer's Whitespace pre-tokenizer never learns merges that span
word boundaries). A subsequent (K, M) with the same K skips re-encoding.

Env:
  BPE_K     (default 1000)   top-K GCs kept atomic
  BPE_M     (default 1000)   number of BPE merges to train
  BPE_OUT   (default experiment1/artifacts/uitm_gc_bpe_K<K>_M<M>)
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent
CACHE = EXP1 / "_cache"
sys.path.insert(0, str(HERE))


def _label(k: int) -> str:
    return f"{k // 1000}k" if k >= 1000 and k % 1000 == 0 else str(k)


def pua_iter():
    for cp in range(0xE000, 0xF8FF + 1):
        yield chr(cp)
    for cp in range(0xF0000, 0xFFFFE):
        yield chr(cp)
    for cp in range(0x100000, 0x10FFFE):
        yield chr(cp)


def main():
    K = int(os.environ.get("BPE_K", "1000"))
    M = int(os.environ.get("BPE_M", "1000"))
    OUT = Path(os.environ.get(
        "BPE_OUT",
        str(EXP1 / "artifacts" / f"uitm_gc_bpe_K{_label(K)}_M{_label(M)}")))

    # ---- 1. master vocab + master PUA ----
    print("[1/5] loading master GC freq + PUA mapping")
    freq = json.loads((CACHE / "master_gc_freq.json").read_text(encoding="utf-8"))
    master_gc_to_pua: Dict[str, str] = json.loads(
        (CACHE / "master_gc_to_pua.json").read_text(encoding="utf-8"))
    master_pua_to_gc: Dict[str, str] = {p: g for g, p in master_gc_to_pua.items()}
    ranked = sorted(freq.items(), key=lambda kv: -kv[1])
    print(f"      master vocab: {len(ranked):,} GCs")

    # ---- 2. select new base ----
    print(f"\n[2/5] selecting new base: top-{K} GCs + char fallback alphabet")
    top_K_gcs = set(g for g, _ in ranked[:K])
    chars = set()
    for g, _ in ranked:
        for ch in g:
            chars.add(ch)
    print(f"      top-K size: {len(top_K_gcs):,}")
    print(f"      char fallback: {len(chars):,}")
    new_base: List[str] = []
    seen = set()
    for g in [g for g, _ in ranked[:K]] + sorted(chars):
        if g not in seen:
            new_base.append(g); seen.add(g)
    print(f"      new base size: {len(new_base):,} (top-K ∪ chars, deduped)")

    pit = pua_iter()
    new_gc_to_pua: Dict[str, str] = {}
    new_pua_to_gc: Dict[str, str] = {}
    for g in new_base:
        c = next(pit)
        new_gc_to_pua[g] = c
        new_pua_to_gc[c] = g

    # ---- 3. re-encode master PUA corpus ----
    # Cache name is suffixed "_wb" (word-boundary separated): every GC
    # ending in '_' (i.e. word-final) is followed by an ASCII space, so
    # the Whitespace pre-tokenizer in step 4 splits the stream into
    # words and BPE cannot learn merges that span word boundaries.
    NEW_PUA = CACHE / f"pua_K{_label(K)}_wb.txt"
    if NEW_PUA.exists() and NEW_PUA.stat().st_size > 0:
        print(f"\n[3/5] reusing re-encoded PUA corpus  {NEW_PUA}")
    else:
        print(f"\n[3/5] re-encoding master PUA corpus -> {NEW_PUA}")
        t0 = time.time()
        # Build the remap table once: for each master PUA char, what string
        # of NEW PUA chars do we emit? A trailing ASCII space is appended
        # iff the underlying GC ends with '_', marking a word boundary
        # that the BPE trainer's Whitespace pre-tokenizer will respect.
        remap: Dict[str, str] = {}
        for old_p, gc in master_pua_to_gc.items():
            if gc in top_K_gcs:
                s = new_gc_to_pua[gc]
            else:
                # decompose to chars; chars not in new_base are dropped
                chars_seq = []
                for ch in gc:
                    if ch in new_gc_to_pua:
                        chars_seq.append(new_gc_to_pua[ch])
                s = "".join(chars_seq)
            if s and gc.endswith("_"):
                s = s + " "
            remap[old_p] = s
        print(f"      remap built ({time.time()-t0:.1f}s)")
        t0 = time.time()
        n_lines = 0
        with (CACHE / "master_pua.txt").open(encoding="utf-8") as in_f, \
                NEW_PUA.open("w", encoding="utf-8") as out_f:
            for line in in_f:
                line = line.rstrip("\n")
                if not line:
                    continue
                new_line = "".join(remap.get(ch, "") for ch in line)
                if new_line:
                    out_f.write(new_line + "\n")
                    n_lines += 1
        print(f"      wrote {n_lines:,} lines, "
              f"{NEW_PUA.stat().st_size/(1024*1024):.0f} MB "
              f"({time.time()-t0:.0f}s)")

    # ---- 4. train BPE ----
    print(f"\n[4/5] training BPE in new PUA space  (target merges = {M:,})")
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=len(new_base) + M + 1,
        special_tokens=["<unk>"],
        initial_alphabet=list(new_gc_to_pua.values()),
        min_frequency=2, show_progress=True,
    )
    tk.train([str(NEW_PUA)], trainer)

    # ---- 5. map merges back + package ----
    print("\n[5/5] mapping merges back to GC space and packaging")
    state = json.loads(tk.to_str())
    merges_pua: List[Tuple[str, str]] = []
    for m in state.get("model", {}).get("merges", []):
        if isinstance(m, str):
            parts = m.split(" ", 1)
            if len(parts) == 2:
                merges_pua.append((parts[0], parts[1]))
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            merges_pua.append((m[0], m[1]))
    print(f"      read {len(merges_pua):,} merges")

    def back(s):
        return "".join(new_pua_to_gc.get(c, "?") for c in s)
    merges_gc: List[Tuple[str, str]] = [(back(a), back(b)) for a, b in merges_pua]

    vocab: Dict[str, int] = {"<pad>": 0, "<unk>": 1, "</s>": 2}
    for g in new_base:
        if g not in vocab:
            vocab[g] = len(vocab)
    for a, b in merges_gc:
        s = a + b
        if s not in vocab:
            vocab[s] = len(vocab)
    print(f"      final vocab: {len(vocab):,}  (specials=3 + base={len(new_base):,} "
          f"+ merges added {len(vocab)-3-len(new_base):,})")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    with (OUT / "merges.txt").open("w", encoding="utf-8") as f:
        for a, b in merges_gc:
            f.write(f"{a}\t{b}\n")
    (OUT / "special_tokens_map.json").write_text(json.dumps({
        "pad_token": "<pad>", "unk_token": "<unk>", "eos_token": "</s>",
    }, indent=2), encoding="utf-8")
    (OUT / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": {
            "0": {"content": "<pad>", "special": True, "lstrip": False,
                  "normalized": False, "rstrip": False, "single_word": False},
            "1": {"content": "<unk>", "special": True, "lstrip": False,
                  "normalized": False, "rstrip": False, "single_word": False},
            "2": {"content": "</s>", "special": True, "lstrip": False,
                  "normalized": False, "rstrip": False, "single_word": False},
        },
        "auto_map": {
            "AutoTokenizer": [
                "tokenization_uitm_gc_bpe.UITMGCBPETokenizer", None]},
        "tokenizer_class": "UITMGCBPETokenizer",
        "model_max_length": 2048,
        "pad_token": "<pad>", "unk_token": "<unk>", "eos_token": "</s>",
    }, indent=2), encoding="utf-8")
    shutil.copy(HERE / "tokenization_uitm_gc_bpe.py",
                OUT / "tokenization_uitm_gc_bpe.py")
    shutil.copy(HERE / "gc_segment.py", OUT / "gc_segment.py")
    print(f"      done -> {OUT}")


if __name__ == "__main__":
    main()
