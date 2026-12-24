# Uzbek Pretraining Corpus

The CPT-v1.0.0 candidate is a continued-pretraining corpus for Uzbek Latin and Cyrillic. It is assembled from source PDFs through OCR, correction, source-aware recovery, and section validation. Bilingual material remains with its source section. Wholly foreign sections have a companion collection.

## Training format

The training export is one UTF-8 NFC JSONL file. Each row has a single `text` field containing one complete logical section or dictionary entry. Decoded paragraphs are separated by two newline characters. Row IDs, PDF hashes, physical page numbers, source hierarchy, model lineage, and candidate provenance live in companion manifests.

## Unicode policy

UNORM-v1.1 uses U+02BB (ʻ) for the letters Oʻ and Gʻ and U+02BC (ʼ) for the tutuq sign. It applies Uzbek lexical rules to decoded text and preserves punctuation in protected technical and foreign-language spans. Unresolved critical Unicode cases are excluded with provenance. Training tokens use the pinned Gemma 4 12B revision `1a2c7729392586f5ecddae8807ee2ef741eabb9a`.

## Source review and rights

The frozen snapshot has 1,000,092 physical pages. Training coverage is reported separately for fully and partially staged pages. Scan-only prose, complex tables, formulas, chemical structures, reading order, and incomplete cross-page sections require source evidence. Collection catalog URLs and licensing fields are recorded where available. Unverified licensing does not establish redistribution rights. This candidate is for local review pending source validation and redistribution clearance.
