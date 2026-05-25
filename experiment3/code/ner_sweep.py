"""NER token-classification sweep (Naamapadam) for v4's 7 tokenizers.

Ported from v3/code/ner_sweep.py with two simplifications:
  - 7 tokenizers (4 v4-trained + 3 pretrained). uitm_gc and baseline_itrbpe
    are dropped from the v4 suite.
  - No per-word ITRANS pre-conversion (was only needed for baseline_itrbpe).

For each tokenizer:
  1. Build a T5 encoder + linear classifier over 9 BIO labels.
  2. Train on the union of all 11 Naamapadam train splits, capped at
     MAX_TRAIN_PER_LANG per language.
  3. Evaluate per-language test span-F1; write rows to v4/artifacts/ner.csv.

Two encoding paths:
  - Slow GC (uitm_gc_phonetic) tokenizer: tokenize the full sentence,
    walk the '_' word-boundary markers to map labels to the first
    sub-token of each word.
  - Fast HF tokenizers (the other 6): pass words pre-split with
    is_split_into_words=True; align labels via word_ids().

Sharding: CLEAN_DEVICE / CLEAN_TOKS / CLEAN_OUT_CSV.

Run: python ner_sweep.py
"""
import csv
import io
import json
import os
import random
import time
import zipfile
from functools import lru_cache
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
OUT_CSV = Path(os.environ.get("CLEAN_OUT_CSV", str(ARTIFACTS / "ner.csv")))

# ---------- settings ----------
SEED = 0
EPOCHS = int(os.environ.get("CLEAN_EPOCHS", "10"))
PATIENCE = int(os.environ.get("CLEAN_PATIENCE", "2"))
BATCH_SIZE = 16
MAX_TRAIN_PER_LANG = 10_000  # random per-language cap (load_naamapadam shuffles, seed 42)
MAX_LEN = 512  # generous cap so the higher-fertility GC tokenizer doesn't
               # truncate long sentences while the subword tokenizers fit
               # easily -- removes truncation as a confound across tokenizers.
DEVICE = os.environ.get("CLEAN_DEVICE", "cuda:0")

D_MODEL  = int(os.environ.get("T5_D_MODEL",  "512"))
D_KV     = int(os.environ.get("T5_D_KV",     "32"))
D_FF     = int(os.environ.get("T5_D_FF",     "2048"))
N_LAYERS = int(os.environ.get("T5_N_LAYERS", "4"))
N_HEADS  = int(os.environ.get("T5_N_HEADS",  "8"))
DROPOUT  = float(os.environ.get("T5_DROPOUT","0.1"))

LANGS = ["hi", "bn", "mr", "ta", "te", "kn", "ml", "pa", "gu", "or", "as"]
LABEL_LIST = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-OTH", "I-OTH"]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
NUM_LABELS = len(LABEL_LIST)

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


# ---------- Naamapadam loader (HF) ----------
from huggingface_hub import hf_hub_download


@lru_cache(maxsize=64)
def _load_zip_bytes(lang):
    p = hf_hub_download("ai4bharat/naamapadam", f"data/{lang}_IndicNER_v1.0.zip",
                        repo_type="dataset", token=HF_TOKEN)
    return Path(p).read_bytes()


def _read_split(lang, split):
    z = zipfile.ZipFile(io.BytesIO(_load_zip_bytes(lang)))
    out = []
    with z.open(f"{lang}_{split}.json") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            words, tags = ex["words"], ex["ner"]
            if len(words) == len(tags):
                out.append((words, tags))
    return out


def load_naamapadam(lang, max_train=None):
    out = {"train": _read_split(lang, "train"),
           "val": _read_split(lang, "val"),
           "test": _read_split(lang, "test")}
    if max_train and len(out["train"]) > max_train:
        rng = random.Random(42)
        rng.shuffle(out["train"])
        out["train"] = out["train"][:max_train]
    return out


# ---------- torch / model ----------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, ConcatDataset, DataLoader
from transformers import AutoTokenizer, T5Config, T5EncoderModel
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
    return t


# ---------- two encoders: slow GC vs fast HF ----------
def encode_uitm(words, tags, tok):
    """Slow GC path: tokenize full sentence, find word boundaries via '_'."""
    toks = tok.tokenize(" ".join(words))
    ids = tok.convert_tokens_to_ids(toks)
    labels = []
    wi, is_first = 0, True
    for t in toks:
        if wi >= len(words):
            labels.append(-100)
            continue
        labels.append(LABEL2ID.get(tags[wi], 0) if is_first else -100)
        if t.endswith("_"):
            wi += 1
            is_first = True
        else:
            is_first = False
    return ids[:MAX_LEN], labels[:MAX_LEN]


def encode_fast(words, tags, tok):
    """Fast HF path: pre-split words, use word_ids() for alignment."""
    enc = tok(words, is_split_into_words=True, add_special_tokens=False,
              truncation=True, max_length=MAX_LEN)
    ids = enc["input_ids"]
    labels = []
    prev = None
    for wid in enc.word_ids():
        if wid is None:
            labels.append(-100)
        elif wid != prev:
            labels.append(LABEL2ID.get(tags[wid], 0))
        else:
            labels.append(-100)
        prev = wid
    return ids, labels


class NaamapadamDS(Dataset):
    def __init__(self, pairs, tok, encode_fn):
        self.pairs = pairs
        self.tok = tok
        self.enc = encode_fn

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        words, tags = self.pairs[i]
        ids, labels = self.enc(words, tags, self.tok)
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    bs = len(batch)
    src = torch.full((bs, L), pad_id, dtype=torch.long)
    mask = torch.zeros((bs, L), dtype=torch.long)
    lab = torch.full((bs, L), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        src[i, :n] = torch.tensor(b["input_ids"])
        mask[i, :n] = 1
        lab[i, :n] = torch.tensor(b["labels"])
    return {"input_ids": src, "attention_mask": mask, "labels": lab}


# ---------- T5 encoder + linear classifier ----------
class T5EncTokCls(nn.Module):
    def __init__(self, encoder, num_labels, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(encoder.config.d_model, num_labels)
        self.num_labels = num_labels

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.dropout(self.encoder(input_ids=input_ids,
                                      attention_mask=attention_mask).last_hidden_state)
        logits = self.classifier(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, self.num_labels),
                                   labels.view(-1), ignore_index=-100)
        return {"logits": logits, "loss": loss}


def build_model(tok, device):
    cfg = T5Config(
        vocab_size=len(tok), d_model=D_MODEL, d_kv=D_KV, d_ff=D_FF,
        num_layers=N_LAYERS, num_decoder_layers=N_LAYERS, num_heads=N_HEADS,
        dropout_rate=DROPOUT, layer_norm_epsilon=1e-6, feed_forward_proj="relu",
        is_encoder_decoder=False, use_cache=False,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    enc = T5EncoderModel(cfg)
    return T5EncTokCls(enc, NUM_LABELS, DROPOUT).to(device)


# ---------- BIO span extraction + scoring ----------
def to_spans(tags):
    spans, cur = [], None
    for i, t in enumerate(tags):
        if t == "O" or t not in LABEL2ID:
            if cur is not None:
                spans.append(cur)
                cur = None
        elif t.startswith("B-"):
            if cur is not None:
                spans.append(cur)
            cur = (t[2:], i, i + 1)
        elif t.startswith("I-"):
            if cur is not None and cur[0] == t[2:]:
                cur = (cur[0], cur[1], i + 1)
            else:
                if cur is not None:
                    spans.append(cur)
                cur = (t[2:], i, i + 1)
    if cur is not None:
        spans.append(cur)
    return set(spans)


@torch.no_grad()
def evaluate(model, tok, encode_fn, lang, device, batch_size=32):
    test = _read_split(lang, "test")
    pad_id = tok.pad_token_id
    all_pred, all_gold = [], []
    for i in range(0, len(test), batch_size):
        chunk = test[i:i + batch_size]
        items = []
        for w, t in chunk:
            ids, labels = encode_fn(w, t, tok)
            items.append({"input_ids": ids, "labels": labels})
        batch = collate(items, pad_id)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        preds = out["logits"].argmax(-1).cpu()
        labels = batch["labels"].cpu()
        for j, (_, gold_tags) in enumerate(chunk):
            pt = [ID2LABEL[p] for p, l in zip(preds[j].tolist(), labels[j].tolist()) if l != -100]
            if len(pt) < len(gold_tags):
                pt += ["O"] * (len(gold_tags) - len(pt))
            else:
                pt = pt[:len(gold_tags)]
            all_pred.append(pt)
            all_gold.append(gold_tags)

    tp = fp = fn = n_correct = 0
    for pt, gt in zip(all_pred, all_gold):
        gs, ps = to_spans(gt), to_spans(pt)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
        if pt == gt:
            n_correct += 1
    prec = 100.0 * tp / (tp + fp) if (tp + fp) else 0.0
    rec = 100.0 * tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    seq_acc = 100.0 * n_correct / max(1, len(test))
    return {"lang": lang, "n_test": len(test),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 3), "recall": round(rec, 3),
            "F1": round(f1, 3), "seq_acc": round(seq_acc, 3)}


# ---------- per-tokenizer train + eval ----------
def run_one(name, spec, kwargs):
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}\n=== {name} (ner) on {device} ===\n{'='*70}", flush=True)
    seed_everything(SEED)
    tok = load_tok(spec, kwargs)
    encode_fn = encode_fast if tok.is_fast else encode_uitm
    print(f"  vocab_size={len(tok)}  fast={tok.is_fast}  encoder={encode_fn.__name__}", flush=True)

    train_subs, val_subs = [], []
    for L in LANGS:
        sp = load_naamapadam(L, max_train=MAX_TRAIN_PER_LANG)
        train_subs.append(NaamapadamDS(sp["train"], tok, encode_fn))
        val_subs.append(NaamapadamDS(sp["val"], tok, encode_fn))
        print(f"  [{L}] train={len(sp['train'])} val={len(sp['val'])} test={len(sp['test'])}",
              flush=True)

    pad_id = tok.pad_token_id
    gen = torch.Generator()
    gen.manual_seed(SEED)
    train_loader = DataLoader(ConcatDataset(train_subs), batch_size=BATCH_SIZE,
                              shuffle=True, collate_fn=lambda b: collate(b, pad_id),
                              num_workers=4, pin_memory=True, drop_last=True, generator=gen)
    val_loader = DataLoader(ConcatDataset(val_subs), batch_size=64,
                            collate_fn=lambda b: collate(b, pad_id),
                            num_workers=4, pin_memory=True)

    model = build_model(tok, device)
    opt = Adafactor(model.parameters(), lr=None, weight_decay=0.01,
                    relative_step=True, scale_parameter=True, warmup_init=True)

    # Use CSV stem as the save dir id so concurrent arch variants of the
    # same tokenizer don't overwrite each other's model.pt.
    _run_tag = Path(os.environ.get("CLEAN_OUT_CSV", "")).stem or f"ner-multi-{name}"
    save_dir = OUTPUTS / _run_tag
    save_dir.mkdir(parents=True, exist_ok=True)

    def run_test_eval(model, verbose=False):
        """Per-lang test eval. Returns (rows, F1_weighted, F1_micro, total_n)."""
        model.eval()
        rows = []
        tot_tp = tot_fp = tot_fn = tot_n = 0
        sum_f1_w = 0.0
        if verbose:
            print("  evaluating per-lang test sets:", flush=True)
        for L in LANGS:
            r = evaluate(model, tok, encode_fn, L, device)
            if verbose:
                print(f"    [{L}]  F1={r['F1']:>6.2f}  prec={r['precision']:>6.2f}  "
                      f"rec={r['recall']:>6.2f}  (n={r['n_test']})", flush=True)
            for k in ("F1", "precision", "recall", "seq_acc", "n_test"):
                rows.append({"tokenizer": name, "lang": L, "metric": k, "value": r[k]})
            tot_tp += r["tp"]
            tot_fp += r["fp"]
            tot_fn += r["fn"]
            tot_n += r["n_test"]
            sum_f1_w += r["F1"] * r["n_test"]
        wt_f1 = round(sum_f1_w / max(1, tot_n), 3)
        micro_p = 100.0 * tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
        micro_r = 100.0 * tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
        micro_f1 = round(2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0, 3)
        return rows, wt_f1, micro_f1, tot_n
        

    best_val = float("inf")
    no_improve = 0
    last_ep = 0
    for ep in range(1, EPOCHS + 1):
        last_ep = ep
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
                loss = out["loss"]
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
                    vloss += model(**batch)["loss"].item()
                vn += 1
        vloss /= max(1, vn)

        # No per-epoch test eval -- best on val loss, one final eval.
        marker = ""
        if vloss < best_val:
            best_val = vloss
            no_improve = 0
            torch.save({"encoder_state_dict": model.encoder.state_dict(),
                        "classifier_state_dict": model.classifier.state_dict(),
                        "encoder_config": model.encoder.config.to_dict()},
                       save_dir / "model.pt")
            marker = "  <- best"
        else:
            no_improve += 1
        print(f"  [{name}] ep {ep:>2}/{EPOCHS}  train={tloss:.4f}  val={vloss:.4f}  "
              f"({time.time()-t0:.0f}s){marker}", flush=True)
        if PATIENCE > 0 and no_improve >= PATIENCE:
            print(f"  [{name}] early stop: no val improvement for "
                  f"{no_improve} epochs (patience={PATIENCE})", flush=True)
            break

    # Final eval: reload best checkpoint, re-evaluate to write CSV rows.
    ckpt = torch.load(save_dir / "model.pt", map_location=device, weights_only=False)
    cfg = T5Config(**ckpt["encoder_config"])
    enc = T5EncoderModel(cfg)
    enc.load_state_dict(ckpt["encoder_state_dict"])
    model = T5EncTokCls(enc, NUM_LABELS, DROPOUT).to(device)
    model.classifier.load_state_dict(ckpt["classifier_state_dict"])
    rows, wt_f1, micro_f1, tot_n = run_test_eval(model, verbose=True)
    print(f"  [{name}] F1_weighted={wt_f1}  F1_micro={micro_f1}  (N={tot_n})", flush=True)
    rows.append({"tokenizer": name, "lang": "AVG", "metric": "F1_weighted", "value": wt_f1})
    rows.append({"tokenizer": name, "lang": "AVG", "metric": "F1_micro", "value": micro_f1})
    rows.append({"tokenizer": name, "lang": "AVG", "metric": "n_test", "value": tot_n})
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
