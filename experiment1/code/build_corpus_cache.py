"""Step 1: GC-tokenize the training corpora into a master PUA cache and
produce a master GC-frequency table.

Outputs (under ``experiment1/_cache/``):
  master_gc_freq.json    -- { "<GC>": count, ... }
  master_gc_to_pua.json  -- { "<GC>": "<single PUA char>", ... }
  master_pua.txt         -- one PUA-encoded line per source line

Subsequent builds (``build_gc_bpe.py``) start from this cache: they choose
the top-K GCs and a char-fallback alphabet, then re-encode the master PUA
file through their own (smaller) PUA mapping with char-decomposition for
the non-top-K GCs. That is much cheaper than re-tokenizing the corpus.

Env:
  DATA_ROOT  (default ``./data``)
             expected to contain the three training subcorpora:
             ``raw_clean_100k_v2/<lang>.txt``,
             ``ipa_100k_cleaned_v3/<lang>.txt``,
             ``itrans_100k_cleaned_v2/<lang>.txt``.
"""
import json
import os
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "./data")).resolve()
CORPUS_DIRS = [
    DATA_ROOT / "data_cleaning" / "raw_clean_100k_v2",
    DATA_ROOT / "data_cleaning" / "ipa_100k_cleaned_v3",
    DATA_ROOT / "data_cleaning" / "itrans_100k_cleaned_v2",
]
LANGS = ["hi", "bn", "mr", "ta", "te", "kn", "ml", "pa", "gu", "or", "as"]

CACHE = EXP1 / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from gc_segment import get_gc_tokens


def line_to_gcs(line: str) -> list:
    """GC-tokenize a line word by word.

    Each word is segmented as ``word + " "``, so every word-final GC --
    including the line-final word's -- carries the '_' boundary marker.
    This guarantees the BPE trainer (which gets an ASCII space after every
    '_'-ending GC) can never learn a merge that spans a word boundary.
    """
    toks = []
    for word in line.split():
        toks.extend(get_gc_tokens(word + " "))
    return toks

FREQ_PATH = CACHE / "master_gc_freq.json"
MAP_PATH = CACHE / "master_gc_to_pua.json"
PUA_PATH = CACHE / "master_pua.txt"


def pua_iter():
    for cp in range(0xE000, 0xF8FF + 1):
        yield chr(cp)
    for cp in range(0xF0000, 0xFFFFE):
        yield chr(cp)
    for cp in range(0x100000, 0x10FFFE):
        yield chr(cp)


def main():
    if PUA_PATH.exists() and FREQ_PATH.exists() and MAP_PATH.exists() \
            and PUA_PATH.stat().st_size > 0:
        print(f"[skip] cache already built: {PUA_PATH} "
              f"({PUA_PATH.stat().st_size/(1024*1024):.0f} MB)")
        print(f"       master vocab: "
              f"{len(json.loads(FREQ_PATH.read_text())):,} GCs")
        return

    # ---- pass 1: collect master vocab + freq ----
    print(f"[pass 1] scanning corpora under {DATA_ROOT} to build master GC vocab")
    freq: Counter = Counter()
    t0 = time.time()
    n_lines = 0
    for lang in LANGS:
        for d in CORPUS_DIRS:
            p = d / f"{lang}.txt"
            if not p.exists():
                continue
            with p.open(encoding="utf-8") as fh:
                for line in fh:
                    line = unicodedata.normalize("NFC", line.rstrip("\n"))
                    if not line.strip():
                        continue
                    toks = line_to_gcs(line)
                    if not toks:
                        continue
                    freq.update(toks)
                    n_lines += 1
        print(f"        [{lang}] cum: {n_lines:,} lines, "
              f"{len(freq):,} unique GCs ({time.time()-t0:.0f}s)", flush=True)

    # Master PUA mapping (one PUA codepoint per unique GC, ordered by freq).
    print(f"\n[pass 1 done] {len(freq):,} unique GCs, total "
          f"{sum(freq.values()):,} tokens, {n_lines:,} lines "
          f"({time.time()-t0:.0f}s)")
    pit = pua_iter()
    gc_to_pua = {g: next(pit) for g, _ in freq.most_common()}

    FREQ_PATH.write_text(json.dumps(dict(freq), ensure_ascii=False))
    MAP_PATH.write_text(json.dumps(gc_to_pua, ensure_ascii=False))
    print(f"        wrote {FREQ_PATH.name}, {MAP_PATH.name}")

    # ---- pass 2: write master PUA corpus ----
    print("\n[pass 2] writing master PUA corpus")
    t0 = time.time()
    n_lines = n_tokens = 0
    with PUA_PATH.open("w", encoding="utf-8") as out_f:
        for lang in LANGS:
            for d in CORPUS_DIRS:
                p = d / f"{lang}.txt"
                if not p.exists():
                    continue
                with p.open(encoding="utf-8") as fh:
                    for line in fh:
                        line = unicodedata.normalize("NFC", line.rstrip("\n"))
                        if not line.strip():
                            continue
                        toks = line_to_gcs(line)
                        if not toks:
                            continue
                        pua = "".join(gc_to_pua[t] for t in toks)
                        out_f.write(pua + "\n")
                        n_lines += 1
                        n_tokens += len(pua)
            print(f"        [{lang}] cum: {n_lines:,} lines, "
                  f"{n_tokens:,} PUA chars ({time.time()-t0:.0f}s)", flush=True)
    print(f"\n[done] {n_lines:,} lines, {n_tokens:,} PUA chars, "
          f"{PUA_PATH.stat().st_size/(1024*1024):.0f} MB")


if __name__ == "__main__":
    main()
