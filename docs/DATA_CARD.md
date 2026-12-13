# Corpora and evaluation populations

| Dataset / split | What is held out | Interpretation |
|---|---|---|
| Field Notes, shuffled documents | 36 validation and 36 test documents among 360, seed 42 | New examples of six familiar templates |
| Field Notes, grouped by template | Entire generating templates | Unseen sentence structures with shared names, vocabulary and endings |
| Carroll excerpts, grouped by chapter | Paragraphs from complete unseen chapters | Related prose from one book and author |
| External evaluation | Every document explicitly supplied to a frozen checkpoint | A different evaluation population. Overlap with training is the caller's responsibility |

## Field Notes

The 360 original, MIT-licensed synthetic English documents combine fictional names, places, objects, actions and endings. The default generator uses seed 2026. The shipped JSONL is unchanged, SHA-256 `fb20bb6c201a6edb8288c0326ac1664693fc0e45e0123961517fa0d3bebacf61`. The seed-42 document split has 288 training examples and ordered-text fingerprint `b855088d66534062da60129deb8dc849e2ff47cd0e0d1a21e3b551002704336b`. Text and group fingerprints cover different inputs.

```bash
python scripts/make_corpus.py --output runs/field_notes.jsonl
python scripts/make_corpus.py --with-templates --output runs/annotated.jsonl
lmlab baseline --corpus runs/annotated.jsonl --group-by template
```

Adding template labels consumes no additional random draws. With seed 42, templates 4, 2, 3 and 5 train, template 1 validates and template 6 tests. The groups can share phrases. Variation across these two holdout templates alone cannot establish broad structural generalization.

## Alice's Adventures in Wonderland

The case study uses prose by Lewis Carroll from the Standard Ebooks edition illustrated by John Tenniel. The source edition identifies the original text as US public domain and dedicates editorial contributions under CC0 1.0. The package includes the edition's license statement and provenance metadata. The 12 chapter XHTML files in `data/alice/` come from revision `22e95777836f210049106f953983af7fc13cf40a`. [Pinned edition and license](https://github.com/standardebooks/lewis-carroll_alices-adventures-in-wonderland_john-tenniel/tree/22e95777836f210049106f953983af7fc13cf40a)

The preparation script verifies each chapter's SHA-256, reads direct prose paragraphs under chapter sections, joins inline text, and collapses whitespace. It keeps the first 14 qualifying paragraphs of 40–600 code points per chapter, where available. It excludes headings, verse containers, illustrations and captions. All model text retains its original case and punctuation. Before any split, canonical duplicates are compared after NFKC normalization, case folding and whitespace collapse. The preparer also drops later candidates with character five-gram Jaccard similarity ≥0.85 against a retained paragraph. This rule caught zero duplicates in the selected candidates. It can miss paraphrases.

The result has 167 standalone paragraphs and 35,984 UTF-8 bytes. IDs identify chapter and direct paragraph ordinal. Curly quotes and dashes make byte token counts differ from code-point counts. Treating a paragraph as a document introduces an artificial EOS and removes inter-paragraph context. The opening eligible paragraphs of one English book give a biased sample of prose. Chapters share characters, settings and author's style. The measurements support neither author-held-out nor multilingual performance claims.

```bash
python scripts/prepare_alice.py --output runs/alice.jsonl
python -c "from pathlib import Path; assert Path('runs/alice.jsonl').read_bytes() == Path('src/language_model_lab/assets/alice.jsonl').read_bytes()"
lmlab baseline --corpus @alice
```

The prepared file's SHA-256 is `e34dc5ae24e34339fe822cc16db36484f8fee9619c37810c00aa873236c0fb37`. Both preparation and experiments work offline. The installed wheel carries the prepared data, source hashes and rights notice. The source archive also carries the XHTML. With `@alice` the default group field is `chapter`. Validation contains chapter 1. Test contains chapters 2 and 11. The other nine chapters train.

## Custom JSONL

For training, supply at least ten unique nonempty texts and at least three distinct string-valued groups when grouping. One line can be `{"source":"journal-7","text":"A complete paragraph."}`. The loader rejects normalized duplicate texts before splitting. Specify `--group-by source` when passages are related. Source metadata never becomes model input. For other corpora, identify near duplicates or shared editions during preparation, preferably before choosing groups. The importer's normalized duplicate check alone cannot detect them.

`evaluate` reconstructs the original split and verifies its fingerprint. `evaluate-external` accepts one or more complete documents, scores every supplied text and EOS exactly once, records both corpus fingerprints and preserves the saved tokenizer. It intentionally reports UNK rates and can produce null bits/byte.
