#!/usr/bin/env bash
# Full tokenizer x 5-task sweep at config B (d_model=512, d_ff=2048,
# n_layers=4, n_heads=8), 10 epochs, patience-2 early stopping.
# Runs one tokenizer at a time, three tasks in parallel across 3 GPUs
# (translit on GPU 0, g2p on GPU 1, ner -> ud_lemma -> unimorph on GPU 2).

set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP_DIR="$(dirname "$HERE")"
REPO_ROOT="$(dirname "$EXP_DIR")"
TOKENIZERS="$REPO_ROOT/tokenizers"
LOGDIR="$EXP_DIR/logs_full"
mkdir -p "$LOGDIR"

ts () { date +%H:%M:%S; }

# variant spec: name | tokenizer (local path or HF model id) | kwargs_json
variants=(
    "uitm_gc|$TOKENIZERS/uitm_gc|{}"
    "K2k_M2k|$TOKENIZERS/uitm_gc_bpe|{}"
    "gemma3|google/gemma-3-1b-it|{\"extra_special_tokens\": {}, \"revision\": \"dcc83ea841ab6100d6b47a070329e1ba4cf78752\"}"
    "gpt_oss|openai/gpt-oss-20b|{\"revision\": \"6cee5e81ee83917806bbde320786a8fb61efebee\"}"
    "indicbertv2|ai4bharat/IndicBERTv2-MLM-only|{}"
    "muril|google/muril-base-cased|{}"
    "sarvam_1|sarvamai/sarvam-1|{\"revision\": \"e9607337286ddf496d4a2562b194e489dcf3feea\"}"
    "sarvam_m|sarvamai/sarvam-m|{}"
    "xlm_r|FacebookAI/xlm-roberta-base|{}"
)

run_variant () {
    local spec="$1"
    local name="${spec%%|*}"
    local rest="${spec#*|}"
    local tok_spec="${rest%%|*}"
    local tok_kwargs="${rest#*|}"
    echo "[$(ts)] >>> variant=$name spec=$tok_spec kwargs=$tok_kwargs" \
        | tee -a "$LOGDIR/master.log"

    # GPU 0: translit
    (
        CLEAN_DEVICE=cuda:0 CLEAN_TOK_NAME="$name" \
        CLEAN_TOK_PATH="$tok_spec" CLEAN_TOK_KWARGS="$tok_kwargs" \
        CLEAN_OUT_CSV="$EXP_DIR/translit_${name}.csv" \
            python "$HERE/translit_sweep.py" \
            > "$LOGDIR/translit_${name}.log" 2>&1
    ) &
    P0=$!

    # GPU 1: g2p
    (
        CLEAN_DEVICE=cuda:1 CLEAN_TOK_NAME="$name" \
        CLEAN_TOK_PATH="$tok_spec" CLEAN_TOK_KWARGS="$tok_kwargs" \
        CLEAN_OUT_CSV="$EXP_DIR/g2p_${name}.csv" \
            python "$HERE/g2p_sweep.py" \
            > "$LOGDIR/g2p_${name}.log" 2>&1
    ) &
    P1=$!

    # GPU 2: ner -> ud_lemma -> unimorph
    (
        CLEAN_DEVICE=cuda:2 CLEAN_TOK_NAME="$name" \
        CLEAN_TOK_PATH="$tok_spec" CLEAN_TOK_KWARGS="$tok_kwargs" \
        CLEAN_OUT_CSV="$EXP_DIR/ner_${name}.csv" \
            python "$HERE/ner_sweep.py" \
            > "$LOGDIR/ner_${name}.log" 2>&1
        CLEAN_DEVICE=cuda:2 CLEAN_TOK_NAME="$name" \
        CLEAN_TOK_PATH="$tok_spec" CLEAN_TOK_KWARGS="$tok_kwargs" \
        CLEAN_OUT_CSV="$EXP_DIR/ud_lemma_${name}.csv" \
            python "$HERE/ud_lemma_sweep.py" \
            > "$LOGDIR/ud_lemma_${name}.log" 2>&1
        CLEAN_DEVICE=cuda:2 CLEAN_TOK_NAME="$name" \
        CLEAN_TOK_PATH="$tok_spec" CLEAN_TOK_KWARGS="$tok_kwargs" \
        CLEAN_OUT_CSV="$EXP_DIR/unimorph_${name}.csv" \
            python "$HERE/unimorph_sweep.py" \
            > "$LOGDIR/unimorph_${name}.log" 2>&1
    ) &
    P2=$!

    wait $P0; wait $P1; wait $P2
    echo "[$(ts)] <<< variant=$name DONE" | tee -a "$LOGDIR/master.log"
}

for v in "${variants[@]}"; do
    run_variant "$v"
done

echo "[$(ts)] ===ALL VARIANTS DONE===" | tee -a "$LOGDIR/master.log"
