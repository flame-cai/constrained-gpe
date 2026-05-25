"""Grapheme-cluster segmentation for Indic + IPA + ITRANS corpora.

Self-contained: no dependency on v4/v5.

Algorithm (matches the v4 design):
  - Replace spaces with '_' and treat '_' as a combining mark so each word's
    final GC carries a '_' suffix (this lets the BPE trainer learn merges
    that span the implicit word boundary).
  - Walk the string char by char: combining marks attach to the current
    cluster; base chars start a new cluster; digits are emitted as single
    clusters (no combining marks).
"""
from typing import List


# Combining marks across all 11 Indic scripts + IPA diacritics.
COMBINING_MARKS = frozenset({
    '_',
    # Devanagari
    '्', 'ँ', 'ं', 'ः', 'ा', 'ि', 'ी', 'ु', 'ू', 'ृ', 'ॄ', 'ॢ', 'ॣ',
    'े', 'ै', 'ॆ', 'ो', 'ौ', 'ॊ', '़', 'ॅ', 'ॉ', 'ऺ', 'ऻ', 'ॎ', 'ॏ', 'ॕ', 'ॖ', 'ॗ',
    # Bengali/Assamese
    '্', 'ঁ', 'ং', 'ঃ', 'া', 'ি', 'ী', 'ু', 'ূ', 'ৃ', 'ৄ', 'ৢ', 'ৣ',
    'ে', 'ৈ', 'ো', 'ৌ', '়', 'ৗ',
    # Gurmukhi (Punjabi)
    '੍', 'ਁ', 'ਂ', 'ਃ', 'ਾ', 'ਿ', 'ੀ', 'ੁ', 'ੂ', 'ੇ', 'ੈ', 'ੋ', 'ੌ', '਼',
    # Gujarati
    '્', 'ઁ', 'ં', 'ઃ', 'ા', 'િ', 'ી', 'ુ', 'ૂ', 'ૃ', 'ૄ', 'ૢ', 'ૣ',
    'ે', 'ૈ', 'ો', 'ૌ', '઼', 'ૅ', 'ૉ',
    # Kannada
    '್', 'ಁ', 'ಂ', 'ಃ', 'ಾ', 'ಿ', 'ೀ', 'ು', 'ೂ', 'ೃ', 'ೄ', 'ೢ', 'ೣ',
    'ೆ', 'ೇ', 'ೈ', 'ೊ', 'ೋ', 'ೌ', '಼', 'ೕ', 'ೖ',
    # Malayalam  (regular GC: left-side vowel signs െ േ ൈ ൊ ോ ൌ split off)
    '്', 'ം', 'ഃ', 'ാ', 'ി', 'ീ', 'ു', 'ൂ', 'ൃ', 'ൄ', 'ൢ', 'ൣ', 'ൗ',
    # Oriya
    '୍', 'ଁ', 'ଂ', 'ଃ', 'ା', 'ି', 'ୀ', 'ୁ', 'ୂ', 'ୃ', 'ୄ', 'ୢ', 'ୣ',
    'େ', 'ୈ', 'ୋ', 'ୌ', '଼', 'ୖ', 'ୗ',
    # Tamil  (regular GC: left-side vowel signs ா ெ ொ ோ ௌ ௗ split off)
    '்', 'ஂ', 'ஃ', 'ி', 'ீ', 'ு', 'ூ', 'ே', 'ை',
    # Telugu
    '్', 'ఀ', 'ఁ', 'ం', 'ః', 'ా', 'ి', 'ీ', 'ు', 'ూ', 'ృ', 'ౄ', 'ౢ', 'ౣ',
    'ె', 'ే', 'ై', 'ొ', 'ో', 'ౌ', '఼', 'ౕ', 'ౖ',
    # IPA diacritics (length, aspiration, syllabicity, etc.)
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

# Digits are always emitted as single-char clusters even if the previous
# cluster's end is "open" (no virama / similar).
DIGITS = frozenset(
    '०१२३४५६७८९'   # Devanagari
    '০১২৩৪৫৬৭৮৯'   # Bengali
    '੦੧੨੩੪੫੬੭੮੯'   # Gurmukhi
    '૦૧૨૩૪૫૬૭૮૯'   # Gujarati
    '୦୧୨୩୪୫୬୭୮୯'   # Oriya
    '௦௧௨௩௪௫௬௭௮௯'   # Tamil
    '೦೧೨೩೪೫೬೭೮೯'   # Kannada
    '൦൧൨൩൪൫൬൭൮൯'   # Malayalam
    '౦౧౨౩౪౫౬౭౮౯'   # Telugu
    '1234567890'
)

# After a virama (or IPA tie-bar), the next consonant joins the current cluster.
END_MARKERS = frozenset(['্', '्', '੍', '્', '್', '്', '୍', '்', '్', '͡'])

# Zero-width characters to strip from each output cluster.
_STRIP = ('‌', '‍', '​')  # ZWNJ, ZWJ, ZWSP


def get_gc_tokens(text: str) -> List[str]:
    """Return the list of grapheme clusters for `text`.

    See module docstring for the segmentation rules.
    """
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
