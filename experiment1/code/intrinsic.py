"""v6 step 4: intrinsic metrics on FLORES (fertility, Renyi alpha=2.5,
percentile_freq[3-83]) for all v6 base GC and GC+BPE variants.

Discovers any tokenizer under v6/artifacts/ that has a vocab.json +
tokenizer_config.json. Prints one row per tokenizer.
"""
import math
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
REPO = V6.parent.parent  # .../tokenizer_experiments (experiment1/code -> root)
FLORES = REPO / "data_cleaning" / "flores"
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
    """Return list of (name, artifact_path) sorted in a useful order."""
    art = V6 / "artifacts"
    paths = []
    for p in sorted(art.iterdir()):
        if p.is_dir() and (p / "vocab.json").exists() \
                and (p / "tokenizer_config.json").exists():
            paths.append(p)
    # Order: base GC first (no _M), then GC+BPE
    base = [p for p in paths if "_M" not in p.name]
    bpe = [p for p in paths if "_M" in p.name]
    def k_key(name):
        # uitm_gc -> very large; uitm_gc_K500 -> 500, uitm_gc_K1k -> 1000
        if "_K" not in name:
            return 10 ** 9
        s = name.split("_K", 1)[1].split("_")[0]
        return int(s[:-1]) * 1000 if s.endswith("k") else int(s)
    base.sort(key=lambda p: k_key(p.name))
    bpe.sort(key=lambda p: k_key(p.name))
    return [(p.name, str(p)) for p in base + bpe]


def main():
    texts = load_texts()
    print(f"FLORES texts loaded: {sum(len(v) for v in texts.values()):,} lines "
          f"across {len(texts)} langs\n")

    rows = variants()
    if not rows:
        print("no variants found in v6/artifacts/")
        return

    header = f"{'tokenizer':<32s} {'fert':>7s} {'renyi':>8s} {'pct_freq':>9s} {'vocab':>9s}"
    print(header)
    print("-" * len(header))

    out_csv = V6 / "artifacts" / "intrinsic.csv"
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
