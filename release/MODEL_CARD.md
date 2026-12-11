# ALSI Trankit French v2 (CamemBERT)

Trankit pipeline (tokenizer + sentence splitter, multiword-token expander, tagger, parser, lemmatizer) for French,
for use with the ALSI fork of Trankit (https://github.com/gloignon/trankit). It does **not** load in the official
`trankit` package: the encoder is CamemBERT-base (`almanach/camembert-base`), which stock Trankit cannot use.

Use: `bin/trankit-run INPUT --out OUT --model alsi-fr` (downloads this release once), or from ALSI `parse_text(..., backend = "trankit")`.

## What is different
- **ALSI tagging scheme**: AUX only for real auxiliaries; copulas are VERB ("Le chat est gris": est = VERB; "Il est parti": est = AUX).
- **Sentence splitting**: tokenizer trained on multi-sentence paragraphs; the v1 model could not split running text.
- Encoder CamemBERT-base (MIT licensed model, downloaded separately from Hugging Face on first use).

## Training data
French-GSD (UD) with ALSI corrections (sentences with clear lemma/tokenization errors removed), copula retagged to VERB,
plus ALSI extra sentences. 13,968 train / 1,435 dev sentences. No learner (L2) corpora were used.
The MWT expander and lemmatizer are those of ALSI Trankit v1 (they do not depend on the encoder).

## Evaluation (401-sentence cleaned French-GSD test set, ALSI scheme)
| | UPOS | Lemma | UAS | LAS |
|---|---:|---:|---:|---:|
| gold words as input | 98.70 | 97.16 | 96.06 | 93.96 |

Sentence segmentation on 67 raw paragraphs (1-12 sentences), exact span F1: **97.24** (Stanza 95.7, syntok 90.3, v1 40.6).

## Licenses and attribution

The archive contains trained ALSI model files and a model card. The bundled
ALSI license applies to the custom model components.

Training used [UD French-GSD v2.16](https://github.com/UniversalDependencies/UD_French-GSD/tree/r2.16)
with ALSI annotation corrections and ALSI-authored example sentences.
French-GSD is distributed under [CC BY-SA 4.0](https://universaldependencies.org/treebanks/fr_gsd/).
Please credit its contributors and cite McDonald et al. (2013),
[Universal Dependency Annotation for Multilingual Parsing](https://aclanthology.org/P13-2017/).

[CamemBERT-base](https://huggingface.co/almanach/camembert-base) is downloaded
separately under its own license. The Trankit fork is Apache 2.0.
