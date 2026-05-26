#!/usr/bin/env bash
# Build the GC+BPE tokenizer at K = full GC vocab, M = 31,800 (≈100k total).
#
# This is the "BPE on top of the full GC alphabet" variant: every GC
# stays atomic (no rare-GC char-decomposition), and BPE merges sit on
# top of that base. The resulting vocab is a strict superset of the
# base GC tokenizer plus 31,735 multi-GC merge tokens.
#
# Usage:
#   DATA_ROOT=/path/to/data ./build_gc_bpe_kall_m32k.sh
#
# Output:
#   experiment1/artifacts/uitm_gc_bpe_Kall_M32k/
#
# Prereqs:
#   - DATA_ROOT/data_cleaning/{raw_clean_100k_v2,ipa_100k_cleaned_v3,itrans_100k_cleaned_v2}/<lang>.txt
#   - python with `transformers` and `tokenizers` installed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP1="$(dirname "$HERE")"

# Step 1: corpus cache (idempotent; skips if already built).
python "$HERE/build_corpus_cache.py"

# Step 2: BPE training. K=100000 is well above the master GC inventory,
# so every GC is kept atomic and no GC is char-decomposed. M=31800 makes
# the final vocab land at ~100,100 (3 specials + ~68,400 base + ~31,700
# unique merge outputs).
BPE_K=100000 BPE_M=31800 \
BPE_OUT="$EXP1/artifacts/uitm_gc_bpe_Kall_M32k" \
    python "$HERE/build_gc_bpe.py"

# Step 3 (optional): intrinsic metrics on FLORES.
# python "$HERE/intrinsic.py"
