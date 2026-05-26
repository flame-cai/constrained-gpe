# Performance of Grapheme-Based Tokenizers on Word-level and Natural Language Understanding tasks for Indic Languages

## Layout

```
tokenizers/
  uitm_gc/          grapheme-cluster tokenizer
  uitm_gc_bpe_100k/    GPE tokenizer
  uitm_gc_bpe_c/    constrained GPE tokenizer
experiment1/code/ tokenizer construction, intrinsic metrics
experiment2/code/ NER architecture sweep
experiment3/code/ downstream 5-task sweep (translit, g2p, ner, ud_lemma, unimorph)
```

## Data

Scripts read corpora from `DATA_ROOT` (default: `./data`, override with the
`DATA_ROOT` environment variable). Expected subdirectories:

```
data/unimorph/                    UniMorph inflection tables
data/dakshina/dakshina_dataset_v1.0/   Dakshina transliteration lexicons
data/wikipron/                    WikiPron g2p data
data/ud/                          Universal Dependencies treebanks
data/flores/                      FLORES sentences (intrinsic metrics)
data/data_cleaning/               training corpus (tokenizer construction)
```