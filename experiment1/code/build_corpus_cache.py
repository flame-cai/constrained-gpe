"""v6 step 1: GC-tokenize the 3 corpora (raw + IPA + ITRANS) into a
master PUA cache, and produce a master GC-frequency table.

Outputs:
  v6/_cache/master_gc_freq.json   -- { "<GC>": count, ... }
  v6/_cache/master_gc_to_pua.json -- { "<GC>": "<single PUA char>", ... }
  v6/_cache/master_pua.txt        -- one PUA-encoded line per source line

Each subsequent build (base GC, GC+BPE) starts from this cache: it
chooses top-K GCs + char fallback and re-encodes the master PUA file
through its own (smaller) PUA mapping with char-decomposition for
non-top-K GCs. That's much cheaper than re-tokenizing the corpus.
"""
import json
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
REPO = V6.parent.parent  # .../tokenizer_experiments (experiment1/code -> root)
DATA = REPO / "data_cleaning"
CORPUS_DIRS = [
    DATA / "raw_clean_100k_v2",
    DATA / "ipa_100k_cleaned_v3",
    DATA / "itrans_100k_cleaned_v2",
]
LANGS = ["hi", "bn", "mr", "ta", "te", "kn", "ml", "pa", "gu", "or", "as"]
CACHE = V6 / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from gc_segment import get_gc_tokens


def line_to_gcs(line: str) -> list:
    """GC-tokenize a line word by word.

    Each word is segmented as ``word + " "``, so every word-final GC --
    including the line-final word's -- carries the '_' boundary marker.
    This matches v4 / build_base_gc_v4style.py and guarantees the BPE
    trainer (which gets an ASCII space after every '_'-ending GC) can
    never learn a merge that spans a word boundary.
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
    print("[pass 1] scanning corpora to build master GC vocab")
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
