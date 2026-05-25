"""Count total encoder-input tokens over each downstream task's training
set, for v6 base GC and v6 GC+BPE K2k_M2k.

Loaders + input templates + per-lang caps inlined from the v5 sweeps so
that importing them does NOT trigger any training side-effects.

Run one (task, tokenizer) cell per process via env vars; aggregate at
the parent. CPU-only.

Env:
  V6_TASK  one of: NER | Translit | G2P | UD lemma | UniMorph
  V6_TOK   one of: uitm_gc | K2k_M2k
"""
import csv
import glob
import io
import json
import os
import random
import zipfile
from functools import lru_cache
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["USE_TORCH_XLA"] = "0"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from transformers import AutoTokenizer

# ---------- paths ----------
HERE = Path(__file__).resolve().parent          # v6/code
V6 = HERE.parent
REPO = V6.parent
V4 = REPO / "v4"
V3 = REPO / "v3"

DAKSHINA_ROOT = REPO / "uitm/data_cache/dakshina/dakshina_dataset_v1.0"
WIKIPRON_DIR = REPO / "uitm/data_cache/wikipron"
UNIMORPH_DIR = V3 / "data" / "unimorph"
UD_DIR = V3 / "data" / "ud"

# ---------- tokenizer registry ----------
TOKS = {
    "uitm_gc":  str(V6 / "artifacts" / "uitm_gc"),
    "K2k_M2k":  str(V6 / "artifacts" / "uitm_gc_bpe_K2k_M2k"),
}

# ---------- per-task caps + lang sets (mirror v5 sweeps) ----------
NER_LANGS = ["hi", "bn", "mr", "ta", "te", "kn", "ml", "pa", "gu", "or", "as"]
NER_CAP = 5_000

TR_LANGS = ["hi", "bn", "mr", "ta", "te", "kn", "ml", "pa", "gu", "or", "as"]
TR_CAP = 5_000

G2P_LANGS = ["hi", "bn", "mr", "ta", "te", "kn", "ml", "pa", "gu", "as"]  # no 'or'
G2P_CAP = 10_000
WIKIPRON_FILES = {
    "hi": "hin_deva_broad.tsv", "bn": "ben_beng_broad.tsv",
    "mr": "mar_deva_broad.tsv", "ta": "tam_taml_broad.tsv",
    "te": "tel_telu_broad.tsv", "kn": "kan_knda_broad.tsv",
    "ml": "mal_mlym_broad.tsv", "pa": "pan_guru_broad.tsv",
    "gu": "guj_gujr_broad.tsv", "as": "asm_beng_broad.tsv",
}

UM_LANGS = ["hi", "bn"]
UM_CAP = 10_000
UNIMORPH_FILES = {"hi": "hin/hin", "bn": "ben/ben"}

UD_TRAIN_TREEBANKS = [
    ("hi", "UD_Hindi-HDTB"),
    ("ta", "UD_Tamil-TTB"),
    ("mr", "UD_Marathi-UFAL"),
]
UD_CAP = 10_000

SEED = 0
HF_TOKEN = os.environ.get("HF_TOKEN", "hf_your_token_here")


# ---------- inlined loaders ----------
@lru_cache(maxsize=64)
def _ner_zip_bytes(lang):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("ai4bharat/naamapadam",
                        f"data/{lang}_IndicNER_v1.0.zip",
                        repo_type="dataset", token=HF_TOKEN)
    return Path(p).read_bytes()


def ner_read_train(lang):
    z = zipfile.ZipFile(io.BytesIO(_ner_zip_bytes(lang)))
    out = []
    with z.open(f"{lang}_train.json") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            words, tags = ex["words"], ex["ner"]
            if len(words) == len(tags):
                out.append((words, tags))
    return out


def translit_read_train(lang):
    path = DAKSHINA_ROOT / f"{lang}/lexicons/{lang}.translit.sampled.train.tsv"
    out = []
    with path.open(encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 2:
                continue
            native, roman = row[0].strip(), row[1].strip()
            if native and roman:
                out.append((native, roman))
    return out


def g2p_read_train(lang):
    path = WIKIPRON_DIR / WIKIPRON_FILES[lang]
    pairs = []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 2 and row[0].strip() and row[1].strip():
                pairs.append((row[0].strip(), row[1].strip()))
    rng = random.Random(42)
    rng.shuffle(pairs)
    n = len(pairs)
    n_test = int(n * 0.05)
    n_val = int(n * 0.05)
    return pairs[n_test + n_val:]


def unimorph_read_train(lang):
    path = UNIMORPH_DIR / UNIMORPH_FILES[lang]
    triples = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) != 3:
                continue
            lemma, form, feats = (c.strip() for c in cols)
            if lemma and form and feats:
                triples.add((lemma, form, feats))
    pairs = [(f"{lemma} | {feats}", form) for lemma, form, feats in sorted(triples)]
    rng = random.Random(42)
    rng.shuffle(pairs)
    n = len(pairs)
    n_test = int(n * 0.05)
    n_val = int(n * 0.05)
    return pairs[n_test + n_val:]


def ud_read_train(treebank_dir):
    matches = glob.glob(str(UD_DIR / treebank_dir / "*-ud-train.conllu"))
    if not matches:
        return []
    pairs = set()
    with open(matches[0], encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:
                continue
            form, lemma = cols[1].strip(), cols[2].strip()
            if form and lemma and lemma != "_":
                pairs.add((form, lemma))
    return sorted(pairs)


# ---------- per-task input string lists ----------
def inputs_for(task):
    if task == "NER":
        pool = []
        for L in NER_LANGS:
            tr = ner_read_train(L)
            rng = random.Random(42); rng.shuffle(tr); tr = tr[:NER_CAP]
            pool.extend(" ".join(words) for words, _ in tr)
        return pool
    if task == "Translit":
        pool = []
        for L in TR_LANGS:
            try:
                tr = translit_read_train(L)[:TR_CAP]
            except FileNotFoundError:
                continue
            pool.extend(f"TRANSLITERATE {L}: {s}" for s, _ in tr)
        return pool
    if task == "G2P":
        pool = []
        for L in G2P_LANGS:
            tr = g2p_read_train(L)[:G2P_CAP]
            pool.extend(f"G2P {L}: {s}" for s, _ in tr)
        return pool
    if task == "UD lemma":
        pool = []
        for lang, tb in UD_TRAIN_TREEBANKS:
            tr = ud_read_train(tb)
            if len(tr) > UD_CAP:
                rng = random.Random(SEED); rng.shuffle(tr); tr = tr[:UD_CAP]
            pool.extend(f"LEMMATIZE {lang}: {s}" for s, _ in tr)
        return pool
    if task == "UniMorph":
        pool = []
        for L in UM_LANGS:
            tr = unimorph_read_train(L)[:UM_CAP]
            pool.extend(f"INFLECT {L}: {s}" for s, _ in tr)
        return pool
    raise ValueError(task)


def main():
    task = os.environ.get("V6_TASK")
    tk = os.environ.get("V6_TOK")
    if not task or not tk:
        raise SystemExit("set V6_TASK and V6_TOK")
    tok = AutoTokenizer.from_pretrained(TOKS[tk], trust_remote_code=True)
    ins = inputs_for(task)
    total = 0
    for s in ins:
        total += len(tok(s, add_special_tokens=False)["input_ids"])
    print(f"RESULT\t{task}\t{tk}\t{len(ins)}\t{total}", flush=True)


if __name__ == "__main__":
    main()
