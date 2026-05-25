"""UniMorph morphological inflection sweep for v4's 7 tokenizers.

Ported from v3/code/unimorph_sweep.py with one change:
  - 7 tokenizers (drop uitm_gc; v3 already skipped baseline_itrbpe because its
    ITRANS-Latin vocab can't produce native-script forms).

Given a lemma + UniMorph feature bundle, predict the inflected form.
Same seq2seq T5 architecture as translit / ud_lemma; per-epoch eval removed.

Languages: 6 of the 11 study langs. UniMorph has repos for hin, ben, tel,
kan, guj, asm; the other 5 study langs (mr, ta, ml, pa, or) have no UniMorph
data at all.

Data: UniMorph triples in v3/data/unimorph/{hin,ben,tel,kan,guj,asm}/
(language data, not tokenizer-specific). Deterministic 90/5/5 split per
language (seed 42).

Sharding: CLEAN_DEVICE / CLEAN_TOKS / CLEAN_OUT_CSV.

Run: python unimorph_sweep.py
"""
import csv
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
UNIMORPH_DIR = REPO_ROOT / "v3" / "data" / "unimorph"
OUT_CSV = Path(os.environ.get("CLEAN_OUT_CSV", str(ARTIFACTS / "unimorph.csv")))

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

LANGS = ["hi", "bn", "te", "kn", "gu", "as"]
UNIMORPH_FILES = {"hi": "hin/hin", "bn": "ben/ben", "te": "tel/tel",
                  "kn": "kan/kan", "gu": "guj/guj", "as": "asm/asm"}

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


# ---------- UniMorph loader (deterministic 90/5/5 split) ----------
def load_unimorph_splits(lang):
    """Return {'train': [(src, tgt), ...], 'val': [...], 'test': [...]}.
    src = 'lemma | features', tgt = inflected form."""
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
    return {"test": pairs[:n_test],
            "val": pairs[n_test:n_test + n_val],
            "train": pairs[n_test + n_val:]}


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
        text_in = f"INFLECT {self.lang}: {src}" + eos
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
    print(f"\n{'='*70}\n=== {name} (unimorph) on {device} ===\n{'='*70}", flush=True)
    seed_everything(SEED)
    tok = load_tok(spec, kwargs)

    splits = {}
    train_subs, val_subs = [], []
    for L in LANGS:
        sp = load_unimorph_splits(L)
        if len(sp["train"]) > MAX_TRAIN_PER_LANG:
            sp["train"] = sp["train"][:MAX_TRAIN_PER_LANG]
        splits[L] = sp
        train_subs.append(PairDS(sp["train"], tok, L))
        val_subs.append(PairDS(sp["val"], tok, L))
        print(f"  [{L}] train={len(sp['train'])} val={len(sp['val'])} test={len(sp['test'])}",
              flush=True)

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

    save_dir = OUTPUTS / f"unimorph-multi-{name}"
    save_dir.mkdir(parents=True, exist_ok=True)
    eos = tok.eos_token or ""

    def run_test_eval(model, verbose=False):
        """Per-lang test eval. Returns (rows, weighted_acc, weighted_cer, total_n)."""
        model.eval()
        rows = []
        sum_correct = sum_cer_d = sum_cer_n = total_n = 0
        if verbose:
            print("  evaluating per-lang test sets:", flush=True)
        for L in LANGS:
            pairs = splits[L]["test"]
            if not pairs:
                continue
            inputs = [f"INFLECT {L}: {s}{eos}" for s, _ in pairs]
            targets = [t for _, t in pairs]
            preds = []
            with torch.no_grad():
                for i in range(0, len(inputs), 64):
                    batch = inputs[i:i + 64]
                    enc = tok(batch, padding=True, truncation=True, max_length=MAX_INPUT_LEN,
                              return_tensors="pt", add_special_tokens=False).to(device)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                        enabled=device.type == "cuda"):
                        # repetition_penalty=1.2: suppresses greedy-decode
                        # repetition loops in inflected-form generation.
                        o = model.generate(input_ids=enc["input_ids"],
                                           attention_mask=enc["attention_mask"],
                                           max_length=MAX_TARGET_LEN, num_beams=1,
                                           do_sample=False, repetition_penalty=1.2)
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
                print(f"    [{L}]  acc={acc:>6.2f}  CER={cer:>6.2f}  (n={len(pairs)})", flush=True)
            rows.append({"tokenizer": name, "lang": L, "metric": "infl_acc", "value": acc})
            rows.append({"tokenizer": name, "lang": L, "metric": "CER", "value": cer})
            rows.append({"tokenizer": name, "lang": L, "metric": "n_test", "value": len(pairs)})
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
    rows.append({"tokenizer": name, "lang": "AVG", "metric": "infl_acc_weighted", "value": weighted_acc})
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
