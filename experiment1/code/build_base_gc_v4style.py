"""Build the base GC tokenizer the v4 way (no PUA cache, no BPE).

This replaces the v6/v7 cache pipeline (build_corpus_cache.py ->
build_base_gc.py), which the v4 design does NOT match: it segmented
per line instead of per word and never injected END_MARKERS. This
script follows v4's build_gc_tokenizer.py procedure:

  1. For every word in the 3 corpora: GC-segment word + " ".
  2. vocab = specials + most-common GCs (cap GC_TARGET_VOCAB) +
     forced END_MARKERS (every script's virama + IPA tie bar).
  3. No <extra_id_*> sentinels.

Unlike v4, orphan dependent vowel signs are NOT stripped before
counting -- the regular segmenter splits them off as their own
clusters anyway, so the cleanup changed the vocab by only ~5 tokens.

The GC segmenter is gc_segment.get_gc_tokens -- the same module the
runtime UITMGCBPETokenizer inlines -- so the vocab and inference-time
segmentation agree. Tamil/Malayalam left-side vowel signs are split
off (regular GC), not attached (the phonetic variant).

Packaged as UITMGCBPETokenizer with an empty merges.txt (= base GC).

Env:
  OUT_DIR  (default v7/experiment1/artifacts/uitm_gc_v4base)
"""
import json
import os
import shutil
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent
REPO = EXP1.parent.parent  # .../tokenizer_experiments (v7/experiment1/code -> root)
DATA = REPO / "data_cleaning"
CORPUS_DIRS = [
    DATA / "raw_clean_100k_v2",
    DATA / "ipa_100k_cleaned_v3",
    DATA / "itrans_100k_cleaned_v2",
]
LANGS = ["hi", "bn", "mr", "ta", "te", "kn", "ml", "pa", "gu", "or", "as"]
GC_TARGET_VOCAB = 200_000  # cap; in practice the GC inventory is far smaller

sys.path.insert(0, str(HERE))
from gc_segment import get_gc_tokens, END_MARKERS


def main():
    out = Path(os.environ.get(
        "OUT_DIR", str(EXP1 / "artifacts" / "uitm_gc_v4base")))

    # ---- 1. count grapheme clusters ----
    print("[1/3] counting grapheme clusters from:")
    for d in CORPUS_DIRS:
        print(f"  - {d}")
    counts: Counter = Counter()
    t0 = time.time()
    for lang in LANGS:
        local: Counter = Counter()
        for corpus_dir in CORPUS_DIRS:
            p = corpus_dir / f"{lang}.txt"
            if not p.exists():
                print(f"  [{lang}] missing {p}, skip")
                continue
            with p.open(encoding="utf-8") as fh:
                for line in fh:
                    t = unicodedata.normalize("NFC", line.rstrip("\n"))
                    for word in t.split():
                        if not word:
                            continue
                        local.update(get_gc_tokens(word + " "))
        counts.update(local)
        print(f"  [{lang}] obs={sum(local.values()):,} uniq={len(local):,}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
    print(f"  total unique GCs: {len(counts):,}")

    # ---- 2. build vocab ----
    print("\n[2/3] building vocab")
    vocab = {"<pad>": 0, "<unk>": 1, "</s>": 2}
    for tok, _ in counts.most_common(GC_TARGET_VOCAB - len(vocab)):
        if tok not in vocab:
            vocab[tok] = len(vocab)
    n_before = len(vocab)
    # Force every script's virama (+ IPA tie bar) in as a standalone token.
    # The corpus never has these alone -- a virama always attaches to a
    # consonant -- but natural text has tight consonant+virama+punctuation
    # clusters whose fallback decomposition would otherwise emit <unk>.
    for m in sorted(END_MARKERS):
        if m not in vocab:
            vocab[m] = len(vocab)
    print(f"  vocab: {len(vocab):,}  (specials=3 + GCs={n_before-3:,}"
          f" + forced END_MARKERS={len(vocab)-n_before:,})")

    # ---- 3. package as UITMGCBPETokenizer (empty merges = base GC) ----
    print(f"\n[3/3] packaging -> {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("", encoding="utf-8")
    (out / "special_tokens_map.json").write_text(json.dumps({
        "pad_token": "<pad>", "unk_token": "<unk>", "eos_token": "</s>",
    }, indent=2), encoding="utf-8")
    (out / "tokenizer_config.json").write_text(json.dumps({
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
                out / "tokenization_uitm_gc_bpe.py")
    print(f"  done -> {out}  (vocab={len(vocab):,})")


if __name__ == "__main__":
    main()
