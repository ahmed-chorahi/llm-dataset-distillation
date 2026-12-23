# LLM Dataset Distillation

Shrinks an instruction-tuning dataset using data selection:

1. Remove empty, very short and duplicate examples.
2. Keep a diverse subset with greedy k-center selection on TF-IDF vectors.

## Run

```bash
pip install -r requirements.txt
python distill.py examples/sample.jsonl distilled.jsonl --compression 0.4
```

Input is JSONL with `instruction` and `output` fields. `compression` is the share of rows to remove (cleaning alone may remove more).

## Limitations

The compression rate is a setting, not evidence of quality. Model performance on the reduced data has not been evaluated. To evaluate it, fine-tune the same model on the full and reduced sets and compare both on one held-out test set.

## Test

```bash
pip install pytest
python -m pytest
```
