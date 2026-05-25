#!/usr/bin/env bash
# NER architecture sweep: 4 model sizes x 2 tokenizers = 8 runs.
# Each run writes its own CSV. Jobs are distributed across 3 GPUs in
# 3 lanes that run in parallel.

set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP_DIR="$(dirname "$HERE")"
REPO_ROOT="$(dirname "$EXP_DIR")"
TOKENIZERS="$REPO_ROOT/tokenizers"
OUTDIR="$EXP_DIR/artifacts/ner_arch_sweep"
LOGDIR="$EXP_DIR/_logs/ner_arch"
mkdir -p "$OUTDIR" "$LOGDIR"

EPOCHS=${EPOCHS:-10}
PATIENCE=${PATIENCE:-2}

# arch spec: name d_model d_ff d_kv n_heads n_layers
declare -A ARCH_D_MODEL  ARCH_D_FF  ARCH_D_KV  ARCH_N_HEADS  ARCH_N_LAYERS
for spec in \
    "A 256 1024 64 4 2" \
    "B 512 2048 32 8 4" \
    "C 512 2048 32 8 6" \
    "D 768 3072 64 12 8"; do
    set -- $spec
    name=$1; ARCH_D_MODEL[$name]=$2; ARCH_D_FF[$name]=$3
    ARCH_D_KV[$name]=$4; ARCH_N_HEADS[$name]=$5; ARCH_N_LAYERS[$name]=$6
done

# tokenizer spec: name path
declare -A TOK_PATH
TOK_PATH[uitm_gc]=$TOKENIZERS/uitm_gc
TOK_PATH[K2k_M2k]=$TOKENIZERS/uitm_gc_bpe

run_one () {
    local arch=$1 tok=$2 gpu=$3
    local tag="${arch}__${tok}"
    local log=$LOGDIR/$tag.log
    local csv=$OUTDIR/$tag.csv
    echo "[$(date +%T)] launching $tag on cuda:$gpu  log=$log" >> $LOGDIR/master.log
    CLEAN_TOK_NAME=$tok \
    CLEAN_TOK_PATH=${TOK_PATH[$tok]} \
    CLEAN_DEVICE=cuda:$gpu \
    CLEAN_OUT_CSV=$csv \
    CLEAN_EPOCHS=$EPOCHS \
    CLEAN_PATIENCE=$PATIENCE \
    T5_D_MODEL=${ARCH_D_MODEL[$arch]} \
    T5_D_FF=${ARCH_D_FF[$arch]} \
    T5_D_KV=${ARCH_D_KV[$arch]} \
    T5_N_HEADS=${ARCH_N_HEADS[$arch]} \
    T5_N_LAYERS=${ARCH_N_LAYERS[$arch]} \
        python $HERE/ner_sweep.py >$log 2>&1
    echo "[$(date +%T)] finished $tag" >> $LOGDIR/master.log
}

# Lane assignment (balanced by expected runtime):
#   GPU0: D__uitm_gc, A__uitm_gc
#   GPU1: D__K2k_M2k, B__uitm_gc, A__K2k_M2k
#   GPU2: C__uitm_gc, C__K2k_M2k, B__K2k_M2k

# Stagger lane starts: simultaneous python startup can trigger a
# "Cannot load libtorch_cpu.so" race; 15s spacing avoids it.
(
    run_one D uitm_gc 0
    run_one A uitm_gc 0
) &
sleep 15
(
    run_one D K2k_M2k 1
    run_one B uitm_gc 1
    run_one A K2k_M2k 1
) &
sleep 15
(
    run_one C uitm_gc 2
    run_one C K2k_M2k 2
    run_one B K2k_M2k 2
) &

wait
echo "[$(date +%T)] ===ALL_DONE===" >> $LOGDIR/master.log
