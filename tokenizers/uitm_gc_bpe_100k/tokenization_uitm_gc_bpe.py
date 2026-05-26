"""v6 GC + BPE tokenizer (unified base-GC / GC+BPE).

  - Base GC: load with an empty merges.txt.
  - GC + BPE: load with merges.txt populated.

Inference:
  1) run get_gc_tokens(text) on the full input (with the v4-style
     space→'_' combining-mark trick so end-of-word GCs carry '_').
  2) for each GC: if in vocab keep it; else decompose to characters
     (each char that's in vocab, else <unk>).
  3) apply BPE merges greedy-by-rank over the resulting sequence.
"""
import json
import os
import unicodedata
from typing import Dict, List, Optional, Tuple

from transformers import PreTrainedTokenizer


# ---------- inlined GC segmenter (v4 algorithm) ----------
COMBINING_MARKS = frozenset({
    '_',
    '्', 'ँ', 'ं', 'ः', 'ा', 'ि', 'ी', 'ु', 'ू', 'ृ', 'ॄ', 'ॢ', 'ॣ',
    'े', 'ै', 'ॆ', 'ो', 'ौ', 'ॊ', '़', 'ॅ', 'ॉ', 'ऺ', 'ऻ', 'ॎ', 'ॏ', 'ॕ', 'ॖ', 'ॗ',
    '্', 'ঁ', 'ং', 'ঃ', 'া', 'ি', 'ী', 'ু', 'ূ', 'ৃ', 'ৄ', 'ৢ', 'ৣ',
    'ে', 'ৈ', 'ো', 'ৌ', '়', 'ৗ',
    '੍', 'ਁ', 'ਂ', 'ਃ', 'ਾ', 'ਿ', 'ੀ', 'ੁ', 'ੂ', 'ੇ', 'ੈ', 'ੋ', 'ੌ', '਼',
    '્', 'ઁ', 'ં', 'ઃ', 'ા', 'િ', 'ી', 'ુ', 'ૂ', 'ૃ', 'ૄ', 'ૢ', 'ૣ',
    'ે', 'ૈ', 'ો', 'ૌ', '઼', 'ૅ', 'ૉ',
    '್', 'ಁ', 'ಂ', 'ಃ', 'ಾ', 'ಿ', 'ೀ', 'ು', 'ೂ', 'ೃ', 'ೄ', 'ೢ', 'ೣ',
    'ೆ', 'ೇ', 'ೈ', 'ೊ', 'ೋ', 'ೌ', '಼', 'ೕ', 'ೖ',
    # Malayalam regular GC: left-side vowel signs െ േ ൈ ൊ ോ ൌ split off
    '്', 'ം', 'ഃ', 'ാ', 'ി', 'ീ', 'ു', 'ൂ', 'ൃ', 'ൄ', 'ൢ', 'ൣ', 'ൗ',
    '୍', 'ଁ', 'ଂ', 'ଃ', 'ା', 'ି', 'ୀ', 'ୁ', 'ୂ', 'ୃ', 'ୄ', 'ୢ', 'ୣ',
    'େ', 'ୈ', 'ୋ', 'ୌ', '଼', 'ୖ', 'ୗ',
    # Tamil regular GC: left-side vowel signs ா ெ ொ ோ ௌ ௗ split off
    '்', 'ஂ', 'ஃ', 'ி', 'ீ', 'ு', 'ூ', 'ே', 'ை',
    '్', 'ఀ', 'ఁ', 'ం', 'ః', 'ా', 'ి', 'ీ', 'ు', 'ూ', 'ృ', 'ౄ', 'ౢ', 'ౣ',
    'ె', 'ే', 'ై', 'ొ', 'ో', 'ౌ', '఼', 'ౕ', 'ౖ',
    '̪', 'ː', 'ʱ', 'ᵊ', 'ʰ', '̃', '̩', '̯', '̤', '̥', '̬', '̰', '̱', '̲', '̳', '̴', '̵', '̶',
    '̷', '̸', '̹', '̺', '̻', '̼', '̽', '̾', '̿', '̀', '́', '͆', '͇', '͈', '͉',
    '͊', '͋', '͌', '͍', '͎', '͐', '͑', '͒', '͓', '͔', '͕', '͖', '͗', '͘', '͙',
    '͚', '͛', '͜', '͝', '͞', '͟', '͠', '͡', '͢', 'ͣ', 'ͤ', 'ͥ', 'ͦ', 'ͧ', 'ͨ',
    'ͩ', 'ͪ', 'ͫ', 'ͬ', 'ͭ', 'ͮ', 'ͯ', '̚', '̣', '̇', '̈', '̊', '̋', '̌', '̍', '̎',
    '̏', '̓', '̔', '̕', '̖', '̗', '̘', '̙', '̜', '̝', '̞', '̟', '̠', '̡', '̢',
    '̦', '̨',
    'ʲ', 'ʴ', 'ʷ', 'ˑ', 'ˣ', 'ᵄ', 'ᵇ', 'ᶹ',
    '̆', '᷆',
})

DIGITS = frozenset(
    '०१२३४५६७८९'   '০১২৩৪৫৬৭৮৯'   '੦੧੨੩੪੫੬੭੮੯'   '૦૧૨૩૪૫૬૭૮૯'
    '୦୧୨୩୪୫୬୭୮୯'   '௦௧௨௩௪௫௬௭௮௯'   '೦೧೨೩೪೫೬೭೮೯'   '൦൧൨൩൪൫൬൭൮൯'
    '౦౧౨౩౪౫౬౭౮౯'   '1234567890'
)
END_MARKERS = frozenset(['্', '्', '੍', '્', '್', '്', '୍', '்', '్', '͡'])
_STRIP = ('‌', '‍', '​')


def get_gc_tokens(text: str) -> List[str]:
    text = text.replace(" ", "_")
    out, buf = [], []
    for ch in text:
        if ch not in COMBINING_MARKS:
            if buf and buf[-1] not in END_MARKERS:
                if ch in DIGITS:
                    out.append("".join(buf)); buf = []
                    out.append(ch)
                else:
                    out.append("".join(buf)); buf = [ch]
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf))
    result = []
    for g in out:
        for c in _STRIP:
            g = g.replace(c, "")
        if g:
            result.append(g)
    return result


class UITMGCBPETokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "vocab.json", "merges_file": "merges.txt"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab=None, vocab_file=None, merges=None, merges_file=None,
                 normalization="NFC",
                 unk_token="<unk>", pad_token="<pad>", eos_token="</s>", **kwargs):
        if vocab is None:
            with open(vocab_file, "r", encoding="utf-8") as f:
                vocab = json.load(f)
        vocab = dict(vocab)
        if "<eos>" in vocab and eos_token not in vocab:
            vocab[eos_token] = vocab.pop("<eos>")
        for tok in (pad_token, unk_token, eos_token):
            if tok not in vocab:
                vocab[tok] = len(vocab)
        self.vocab: Dict[str, int] = vocab
        self.ids_to_tokens: Dict[int, str] = {i: t for t, i in vocab.items()}
        self.normalization = normalization

        if merges is None:
            merges = []
            if merges_file is not None and os.path.exists(merges_file):
                with open(merges_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n")
                        if not line or line.startswith("#"):
                            continue
                        a, b = line.split("\t")
                        merges.append((a, b))
        self.bpe_ranks: Dict[Tuple[str, str], int] = {p: i for i, p in enumerate(merges)}
        self._bpe_cache: Dict[Tuple[str, ...], List[str]] = {}

        super().__init__(unk_token=unk_token, pad_token=pad_token,
                         eos_token=eos_token, **kwargs)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.vocab)

    def _bpe(self, gcs: Tuple[str, ...]) -> List[str]:
        if len(gcs) <= 1 or not self.bpe_ranks:
            return list(gcs)
        cached = self._bpe_cache.get(gcs)
        if cached is not None:
            return cached
        word = list(gcs)
        while len(word) > 1:
            best_r = None
            best_i = -1
            for i in range(len(word) - 1):
                r = self.bpe_ranks.get((word[i], word[i + 1]))
                if r is not None and (best_r is None or r < best_r):
                    best_r = r
                    best_i = i
            if best_r is None:
                break
            word = word[:best_i] + [word[best_i] + word[best_i + 1]] + word[best_i + 2:]
        self._bpe_cache[gcs] = word
        return word

    def _decompose_unknown_gc(self, gc: str) -> List[str]:
        out = []
        for ch in gc:
            if ch in self.vocab:
                out.append(ch)
            else:
                out.append(self.unk_token)
        return out

    def _tokenize(self, text: str) -> List[str]:
        if self.normalization:
            text = unicodedata.normalize(self.normalization, text)
        gcs_in = get_gc_tokens(text)
        if not gcs_in:
            return []
        seq: List[str] = []
        for g in gcs_in:
            if g in self.vocab:
                seq.append(g)
            else:
                seq.extend(self._decompose_unknown_gc(g))
        if not seq:
            return []
        merged = self._bpe(tuple(seq))
        out = []
        for t in merged:
            if t in self.vocab:
                out.append(t)
            else:
                out.append(self.unk_token)
        return out

    def _convert_token_to_id(self, token: str) -> int:
        return self.vocab.get(token, self.vocab[self.unk_token])

    def _convert_id_to_token(self, index: int) -> str:
        return self.ids_to_tokens.get(index, self.unk_token)

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        return "".join(tokens).replace("_", " ").strip()

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None):
        os.makedirs(save_directory, exist_ok=True)
        prefix = (filename_prefix + "-") if filename_prefix else ""
        vp = os.path.join(save_directory, prefix + "vocab.json")
        mp = os.path.join(save_directory, prefix + "merges.txt")
        with open(vp, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False)
        with open(mp, "w", encoding="utf-8") as f:
            for pair, _ in sorted(self.bpe_ranks.items(), key=lambda kv: kv[1]):
                f.write(f"{pair[0]}\t{pair[1]}\n")
        return (vp, mp)
