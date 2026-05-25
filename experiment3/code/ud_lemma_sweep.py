"""UD lemmatization sweep for v4's 7 tokenizers.

Ported from v3/code/ud_lemma_sweep.py with three changes:
  - 7 tokenizers (drop uitm_gc and baseline_itrbpe).
  - No ITRANS pre-conversion path (was only for baseline_itrbpe).
  - Zero-shot eval treebanks (bn, ml, gu — languages with no training data)
    are dropped. v3 included them but they collapsed to ~0-2% for every
    tokenizer (training-data coverage limit, not a tokenizer property), so
    they were uninformative. Eval keeps only the in-domain treebanks
    (hi, ta, mr) and the same-language transfer treebanks (hi_pud, ta_mwtt).

Word-level (type-level) lemmatization: given an inflected form, predict
its lemma. Same seq2seq T5 architecture as g2p/translit. Per-epoch eval
removed (best on val loss, single final eval).

Sharding: CLEAN_DEVICE / CLEAN_TOKS / CLEAN_OUT_CSV.

Run: python ud_lemma_sweep.py
"""
import csv
import glob
import os
import random
import time
from pathlib import Path

# ---------- HF token + determinism ----------
HF_TOKEN = "hf_your_token_here"
os.environ.setdefault("HF_TOKEN", HF_TOKEN)
os.environ.setdefault("USE_TORCH_XLA", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------- paths ----------
HERE = Path(__file__).resolve().parent
V4 = HERE.parent
REPO_ROOT = Path("repo_root")  # patched for v7/experiment3
ARTIFACTS = V4 / "artifacts"
OUTPUTS = V4 / "outputs"
# v4 uses the v3 UD treebanks (they're language data, not tokenizer-specific).
UD_DIR = REPO_ROOT / "v3" / "data" / "ud"
OUT_CSV = Path(os.environ.get("CLEAN_OUT_CSV", str(ARTIFACTS / "ud_lemma.csv")))

# ---------- settings ----------
SEED = 0
EPOCHS = int(os.environ.get("CLEAN_EPOCHS", "10"))
PATIENCE = int(os.environ.get("CLEAN_PATIENCE", "2"))
BATCH_SIZE = 16
MAX_TRAIN_PER_LANG = 10_000
MAX_INPUT_LEN = 128
MAX_TARGET_LEN = 64
DEVICE = os.environ.get("CLEAN_DEVICE", "cuda:0")
EVAL_ONLY = bool(os.environ.get("CLEAN_EVAL_ONLY", "").strip())

D_MODEL  = int(os.environ.get("T5_D_MODEL",  "512"))
D_KV     = int(os.environ.get("T5_D_KV",     "32"))
D_FF     = int(os.environ.get("T5_D_FF",     "2048"))
N_LAYERS = int(os.environ.get("T5_N_LAYERS", "4"))
N_HEADS  = int(os.environ.get("T5_N_HEADS",  "8"))
DROPOUT  = float(os.environ.get("T5_DROPOUT","0.1"))

# Treebanks with a train split AND annotated lemmas -> trainable.
TRAIN_TREEBANKS = [
    ("hi", "UD_Hindi-HDTB"),
    ("ta", "UD_Tamil-TTB"),
    ("mr", "UD_Marathi-UFAL"),
]
# (eval_name, treebank_dir, lang). 3 in-domain + 2 same-language transfer.
# Zero-shot (bn/ml/gu) is dropped -- collapsed to ~0% for every tokenizer.
EVAL_TREEBANKS = [
    ("hi",      "UD_Hindi-HDTB",   "hi"),
    ("ta",      "UD_Tamil-TTB",    "ta"),
    ("mr",      "UD_Marathi-UFAL", "mr"),
    ("hi_pud",  "UD_Hindi-PUD",    "hi"),
    ("ta_mwtt", "UD_Tamil-MWTT",   "ta"),
]

TOKENIZERS = [
    # v5: env CLEAN_TOK_NAME and CLEAN_TOK_PATH override the defaults so
    # we can iterate over variants without editing the file.
    (os.environ.get("CLEAN_TOK_NAME", "uitm_gc_bpe"),
     os.environ.get("CLEAN_TOK_PATH", str(ARTIFACTS / "uitm_gc_bpe")),
     __import__("json").loads(os.environ.get("CLEAN_TOK_KWARGS", "{}"))),
]
_only = os.environ.get("CLEAN_TOKS", "").strip()
if _only:
    keep = {x.strip() for x in _only.split(",") if x.strip()}
    TOKENIZERS = [t for t in TOKENIZERS if t[0] in keep]
    print(f"[CLEAN_TOKS] running {[t[0] for t in TOKENIZERS]}", flush=True)


# ---------- CoNLL-U loader ----------
def read_conllu_pairs(treebank_dir, split):
    """Deduplicated [(form, lemma), ...] from a UD treebank split. Skips
    comments, multiword-token ranges, empty nodes, and unannotated lemmas."""
    matches = glob.glob(str(UD_DIR / treebank_dir / f"*-ud-{split}.conllu"))
    if not matches:
        return []
    pairs = set()
    with open(matches[0], encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 4:
                continue
            if "-" in cols[0] or "." in cols[0]:
                continue
            form, lemma = cols[1].strip(), cols[2].strip()
            if form and lemma and lemma != "_":
                pairs.add((form, lemma))
    return sorted(pairs)


# ---------- torch / model ----------
import torch
import torch.nn as nn
from torch.utils.data import Dataset, ConcatDataset, DataLoader
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration
from transformers.optimization import Adafactor


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_tok(spec, kwargs):
    t = AutoTokenizer.from_pretrained(spec, trust_remote_code=True, **kwargs)
    if t.pad_token is None:
        if t.eos_token is not None:
            t.add_special_tokens({"pad_token": "<|t5_pad|>"})
        else:
            t.pad_token = "<pad>"
    # BERT-style tokenizers (muril, indicbertv2) have [SEP] but no EOS. PairDS
    # appends `tok.eos_token or ""` to every target, so without this fallback
    # training targets are unterminated and model.generate has no stop signal
    # -> eval predictions run to max_length and CER blows up.
    if t.eos_token is None and getattr(t, "sep_token", None) is not None:
        t.eos_token = t.sep_token
    t.padding_side = "right"
    return t


def build_t5(tok, device):
    cfg = T5Config(
        vocab_size=len(tok), d_model=D_MODEL, d_kv=D_KV, d_ff=D_FF,
        num_layers=N_LAYERS, num_decoder_layers=N_LAYERS, num_heads=N_HEADS,
        dropout_rate=DROPOUT, layer_norm_epsilon=1e-6, feed_forward_proj="relu",
        is_encoder_decoder=True, use_cache=True,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        decoder_start_token_id=tok.pad_token_id, tie_word_embeddings=True,
    )
    return T5ForConditionalGeneration(cfg).to(device)


class PairDS(Dataset):
    def __init__(self, pairs, tok, lang):
        self.pairs = pairs
        self.tok = tok
        self.lang = lang

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        src, tgt = self.pairs[i]
        eos = self.tok.eos_token or ""
        text_in = f"LEMMATIZE {self.lang}: {src}" + eos
        text_tgt = tgt + eos
        enc = self.tok(text_in, max_length=MAX_INPUT_LEN, padding="max_length",
                       truncation=True, return_tensors="pt", add_special_tokens=False)
        te = self.tok(text_tgt, max_length=MAX_TARGET_LEN, padding="max_length",
                      truncation=True, return_tensors="pt", add_special_tokens=False)
        labels = te["input_ids"].squeeze(0)
        labels = labels.masked_fill(labels == self.tok.pad_token_id, -100)
        return {"input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": labels}


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]


# ---------- per-tokenizer train + eval ----------
def run_one(name, spec, kwargs):
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}\n=== {name} (ud_lemma) on {device} ===\n{'='*70}", flush=True)
    seed_everything(SEED)
    tok = load_tok(spec, kwargs)

    train_subs, val_subs = [], []
    for lang, tb in TRAIN_TREEBANKS:
        tr = read_conllu_pairs(tb, "train")
        va = read_conllu_pairs(tb, "dev")
        if len(tr) > MAX_TRAIN_PER_LANG:
            rng = random.Random(SEED)
            rng.shuffle(tr)
            tr = tr[:MAX_TRAIN_PER_LANG]
        train_subs.append(PairDS(tr, tok, lang))
        val_subs.append(PairDS(va, tok, lang))
        print(f"  [train {lang}/{tb}] train={len(tr)} val={len(va)}", flush=True)

    test_sets = {}
    for ev_name, tb, lang in EVAL_TREEBANKS:
        pairs = read_conllu_pairs(tb, "test")
        test_sets[ev_name] = (pairs, lang)
        tag = "" if any(ev_name == l for l, _ in TRAIN_TREEBANKS) else "  (transfer)"
        print(f"  [eval {ev_name}/{tb}] test={len(pairs)}{tag}", flush=True)

    gen = torch.Generator()
    gen.manual_seed(SEED)
    train_loader = DataLoader(ConcatDataset(train_subs), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4, pin_memory=True,
                              drop_last=True, generator=gen)
    val_loader = DataLoader(ConcatDataset(val_subs), batch_size=64,
                            num_workers=4, pin_memory=True)

    model = build_t5(tok, device)
    opt = Adafactor(model.parameters(), lr=None, weight_decay=0.01,
                    relative_step=True, scale_parameter=True, warmup_init=True)

    save_dir = OUTPUTS / f"ud_lemma-multi-{name}"
    save_dir.mkdir(parents=True, exist_ok=True)
    eos = tok.eos_token or ""

    def run_test_eval(model, verbose=False):
        """Per-treebank test eval. Returns (rows, weighted_acc, weighted_cer, total_n)."""
        model.eval()
        rows = []
        sum_correct = sum_cer_d = sum_cer_n = total_n = 0
        if verbose:
            print("  evaluating per-treebank test sets:", flush=True)
        for ev_name, _, lang in EVAL_TREEBANKS:
            pairs, _ = test_sets[ev_name]
            if not pairs:
                continue
            inputs = [f"LEMMATIZE {lang}: {s}{eos}" for s, _ in pairs]
            targets = [t for _, t in pairs]
            preds = []
            with torch.no_grad():
                for i in range(0, len(inputs), 64):
                    batch = inputs[i:i + 64]
                    enc = tok(batch, padding=True, truncation=True, max_length=MAX_INPUT_LEN,
                              return_tensors="pt", add_special_tokens=False).to(device)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                        enabled=device.type == "cuda"):
                        # No repetition_penalty for ud_lemma: the gold lemma is
                        # almost always a literal substring of the inflected
                        # input, and atomic-cluster tokenizers (uitm_gc) see
                        # the lemma as the same tokens that appear in input.
                        # A >1.0 penalty divides the right-answer logit and
                        # collapsed uitm from 78.78 → 23.88 (audit 2026-05-16).
                        o = model.generate(input_ids=enc["input_ids"],
                                           attention_mask=enc["attention_mask"],
                                           max_length=MAX_TARGET_LEN, num_beams=1,
                                           do_sample=False)
                    preds.extend(tok.batch_decode(o, skip_special_tokens=True))
            correct = cer_d = cer_n = 0
            for p, t in zip(preds, targets):
                pc, tc = p.strip(), t.strip()
                if pc == tc:
                    correct += 1
                cer_d += levenshtein(list(pc), list(tc))
                cer_n += max(1, len(tc))
            acc = round(100 * correct / len(pairs), 3)
            cer = round(100 * cer_d / cer_n, 3)
            if verbose:
                print(f"    [{ev_name}]  acc={acc:>6.2f}  CER={cer:>6.2f}  (n={len(pairs)})", flush=True)
            rows.append({"tokenizer": name, "lang": ev_name, "metric": "lemma_acc", "value": acc})
            rows.append({"tokenizer": name, "lang": ev_name, "metric": "CER", "value": cer})
            rows.append({"tokenizer": name, "lang": ev_name, "metric": "n_test", "value": len(pairs)})
            sum_correct += correct
            total_n += len(pairs)
            sum_cer_d += cer_d
            sum_cer_n += cer_n
        weighted_acc = round(100 * sum_correct / max(1, total_n), 3)
        weighted_cer = round(100 * sum_cer_d / max(1, sum_cer_n), 3)
        return rows, weighted_acc, weighted_cer, total_n

    if EVAL_ONLY:
        print(f"  [{name}] CLEAN_EVAL_ONLY=1 -> skipping training, "
              f"loading saved best from {save_dir / 'best'}", flush=True)
    best_val = float("inf")
    no_improve = 0
    for ep in range(1, EPOCHS + 1) if not EVAL_ONLY else []:
        model.train()
        t0 = time.time()
        tloss = 0.0
        n = 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                out = model(**batch)
                loss = out.loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tloss += loss.item()
            n += 1
        tloss /= max(1, n)

        model.eval()
        vloss = 0.0
        vn = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    vloss += model(**batch).loss.item()
                vn += 1
        vloss /= max(1, vn)

        marker = ""
        if vloss < best_val:
            best_val = vloss
            no_improve = 0
            model.save_pretrained(save_dir / "best")
            marker = "  <- best"
        else:
            no_improve += 1
        print(f"  [{name}] ep {ep:>2}/{EPOCHS}  train={tloss:.4f}  val={vloss:.4f}  "
              f"({time.time()-t0:.0f}s){marker}", flush=True)
        if PATIENCE > 0 and no_improve >= PATIENCE:
            print(f"  [{name}] early stop: no val improvement for "
                  f"{no_improve} epochs (patience={PATIENCE})", flush=True)
            break

    model = T5ForConditionalGeneration.from_pretrained(save_dir / "best").to(device).eval()
    rows, weighted_acc, weighted_cer, total_n = run_test_eval(model, verbose=True)
    print(f"  [{name}] sample-weighted: acc={weighted_acc:.2f}  CER={weighted_cer:.2f}  "
          f"(N={total_n})", flush=True)
    rows.append({"tokenizer": name, "lang": "AVG", "metric": "lemma_acc_weighted", "value": weighted_acc})
    rows.append({"tokenizer": name, "lang": "AVG", "metric": "CER_weighted", "value": weighted_cer})
    rows.append({"tokenizer": name, "lang": "AVG", "metric": "n_test", "value": total_n})
    return rows


def append_rows(csv_path, new_rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["tokenizer", "lang", "metric", "value"]
    existing = []
    if csv_path.exists():
        with csv_path.open() as f:
            existing = list(csv.DictReader(f))
    drop = {(r["tokenizer"], r["lang"], r["metric"]) for r in new_rows}
    kept = [r for r in existing if (r["tokenizer"], r["lang"], r["metric"]) not in drop]
    merged = kept + [{k: str(r[k]) for k in fields} for r in new_rows]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(merged)


if __name__ == "__main__":
    for name, spec, kwargs in TOKENIZERS:
        try:
            rows = run_one(name, spec, kwargs)
            append_rows(OUT_CSV, rows)
            print(f"  -> appended {len(rows)} rows to {OUT_CSV}", flush=True)
        except Exception as e:
            print(f"!!! {name} failed: {type(e).__name__}: {e}", flush=True)
            import traceback
            traceback.print_exc()
