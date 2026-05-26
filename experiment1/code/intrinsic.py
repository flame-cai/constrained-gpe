"""Step 4: intrinsic metrics on FLORES (fertility, Renyi alpha=2.5,
percentile_freq[3-83]) for all base GC and GC+BPE variants.

Discovers any tokenizer under ``experiment1/artifacts/`` and under the
top-level ``tokenizers/`` directory that has a vocab.json +
tokenizer_config.json. Prints one row per tokenizer.

Env:
  DATA_ROOT  (default ``./data``)  expects ``<DATA_ROOT>/flores/<lang>.txt``.
"""
import math
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent
ROOT = EXP1.parent  # v7_github root
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "./data")).resolve()
FLORES = DATA_ROOT / "flores"
LANGS = ["hi", "bn", "mr", "ta", "te", "kn", "ml", "pa", "gu", "or", "as"]

sys.path.insert(0, str(HERE))
from transformers import AutoTokenizer  # noqa: E402


def renyi(token_freqs, alpha=2.5):
    total = sum(token_freqs.values())
    if total == 0 or len(token_freqs) <= 1:
        return 0.0
    probs = [c / total for c in token_freqs.values()]
    if alpha == 1.0:
        H = -sum(p * math.log2(p) for p in probs if p > 0)
    else:
        H = (1.0 / (1.0 - alpha)) * math.log2(sum(p ** alpha for p in probs))
    return H / math.log2(len(token_freqs))


def percentile_freq(token_freqs, lo_pct=3, hi_pct=83):
    if not token_freqs:
        return 0.0
    counts = sorted(token_freqs.values(), reverse=True)
    n = len(counts)
    lo_i = int(n * lo_pct / 100)
    hi_i = int(n * hi_pct / 100)
    band = counts[lo_i:hi_i]
    total = sum(counts)
    return sum(band) / total if total else 0.0


def load_texts():
    out = {}
    for lang in LANGS:
        p = FLORES / f"{lang}.txt"
        if not p.exists():
            continue
        bag = []
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                t = unicodedata.normalize("NFC", line).strip()
                if t:
                    bag.append(t)
        out[lang] = bag
    return out


def variants():
    """Return list of (name, artifact_path) sorted in a useful order.

    Discovers tokenizers in both ``experiment1/artifacts/`` (build outputs)
    and ``<repo>/tokenizers/`` (shipped artifacts). Each must contain a
    ``vocab.json`` and ``tokenizer_config.json``.
    """
    search = [EXP1 / "artifacts", ROOT / "tokenizers"]
    paths = []
    seen_names = set()
    for art in search:
        if not art.exists():
            continue
        for p in sorted(art.iterdir()):
            if not p.is_dir():
                continue
            if not ((p / "vocab.json").exists()
                    and (p / "tokenizer_config.json").exists()):
                continue
            if p.name.endswith(".bak_pre_v4base") or p.name.startswith("__"):
                continue
            if p.name in seen_names:
                continue
            seen_names.add(p.name)
            paths.append(p)

    base = [p for p in paths if "_M" not in p.name]
    bpe = [p for p in paths if "_M" in p.name]

    def k_key(name):
        # uitm_gc -> very large; uitm_gc_K500 -> 500, uitm_gc_K1k -> 1000,
        # uitm_gc_bpe_Kall_M32k -> very large (after the explicit-K configs)
        if "_K" not in name:
            return 10 ** 9
        s = name.split("_K", 1)[1].split("_")[0]
        if s == "all":
            return 10 ** 8
        if s.endswith("k"):
            return int(s[:-1]) * 1000
        return int(s)

    base.sort(key=lambda p: k_key(p.name))
    bpe.sort(key=lambda p: k_key(p.name))
    return [(p.name, str(p)) for p in base + bpe]


def main():
    texts = load_texts()
    print(f"FLORES texts loaded: {sum(len(v) for v in texts.values()):,} lines "
          f"across {len(texts)} langs\n")

    rows = variants()
    if not rows:
        print(f"no variants found under {EXP1 / 'artifacts'} "
              f"or {ROOT / 'tokenizers'}")
        return

    header = f"{'tokenizer':<32s} {'fert':>7s} {'renyi':>8s} {'pct_freq':>9s} {'vocab':>9s}"
    print(header)
    print("-" * len(header))

    out_dir = EXP1 / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "intrinsic.csv"
    import csv as _csv
    csv_rows = [("tokenizer", "fertility", "renyi_alpha2.5",
                 "percentile_freq_3_83", "vocab_size")]
    for name, path in rows:
        try:
            tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        except Exception as e:
            print(f"{name:<32s}  load failed: {e!r}")
            continue
        tot_t = tot_w = 0
        renyis = []
        pctfs = []
        for lang in LANGS:
            if lang not in texts:
                continue
            counts = Counter()
            for t in texts[lang]:
                ids = tok(t, add_special_tokens=False)["input_ids"]
                tot_t += len(ids)
                counts.update(ids)
                tot_w += len(t.split())
            renyis.append(renyi(counts))
            pctfs.append(percentile_freq(counts))
        fert = tot_t / max(1, tot_w)
        renyi_avg = sum(renyis) / len(renyis)
        pct_avg = sum(pctfs) / len(pctfs)
        print(f"{name:<32s} {fert:>7.3f} {renyi_avg:>8.3f} "
              f"{pct_avg:>9.3f} {tok.vocab_size:>9d}", flush=True)
        csv_rows.append((name, f"{fert:.4f}", f"{renyi_avg:.4f}",
                         f"{pct_avg:.4f}", str(tok.vocab_size)))

    with out_csv.open("w", newline="") as fh:
        _csv.writer(fh).writerows(csv_rows)
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
