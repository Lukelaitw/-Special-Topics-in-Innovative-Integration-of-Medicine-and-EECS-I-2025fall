# Architecture Ablation — CNN vs Transformer Contribution

## Context

Reviewer comment ⑤ (in `reviewer`):

> 缺乏消融分析（ablation），不清楚是 CNN 還是 Transformer 部分貢獻更大。
> 若有 CNN-only / Transformer-only baseline 更好。

Goal: produce CNN-only and Transformer-only baselines trained on the same
data with the same protocol as the full EEG-Conformer, then compare against
the existing `best_model.pth`. Write the comparison into a table the report
can cite.

## Variants

| Tag                 | Architecture                                                                 | Status                |
|---------------------|------------------------------------------------------------------------------|-----------------------|
| `full`              | PatchEmbedding (CNN: temporal + spatial conv) → TransformerEncoder×6 → FC    | Already trained       |
| `cnn_only`          | PatchEmbedding (CNN) → FC (no Transformer; FC's input size adjusts)          | Need to train         |
| `transformer_only`  | Linear patch tokeniser → TransformerEncoder×6 → FC                            | Need to train         |

### `cnn_only`
Drops `TransformerEncoder` entirely. The PatchEmbedding output `(B, 61, 40)`
flows straight into a flatten + FC head matching the original
ClassificationHead's `nn.Linear(2440, 256) → ... → Linear(32, 3)` (2440 = 61×40).
Returns `(features, logits)` like Conformer for trainer compatibility.

### `transformer_only`
Replaces PatchEmbedding with a deterministic linear tokeniser that mirrors
the receptive field/temporal-resolution of the CNN tokeniser but without any
inductive bias:

- Reshape `(B, 1, 19, 1000)` → break into non-overlapping time patches of
  length 75 samples (matches CNN's effective patch size after pool/stride):
  ceil(1000/75) = 14 patches, last one padded if needed.
- Each patch flattens to `19 × 75 = 1425` dims.
- Single `nn.Linear(1425, 40)` projects to emb size.
- Output: `(B, 14, 40)` token sequence — fed to TransformerEncoder×6.
- ClassificationHead's FC input becomes `14 × 40 = 560` (replaces the 2440
  in the full model). Returns `(features, logits)`.

This way **the comparison is fair**: same Transformer, same output head
shape conceptually, only the tokeniser differs.

## Training protocol

| Item                | Value                                                  | Rationale                          |
|---------------------|--------------------------------------------------------|------------------------------------|
| Data                | ds004504 via existing `ConformerTrainer` pipeline       | Same loader, same windowing       |
| Train/val/test split| `random_state=42` (matches existing best_model)         | Comparable to full Conformer      |
| Optimizer           | Adam, lr=2e-4, betas=(0.5, 0.999)                       | Identical to full                  |
| Batch size          | 4, grad-accum 4 (effective 16)                          | Identical to full                  |
| Epochs              | 300 max, early stop patience=30 on val accuracy        | Tractable; full uses 2000          |
| Augmentation        | `interaug` segment-and-reconstruct                      | Identical to full                  |
| Random seed         | 42 (same for both variants)                             | Removes init variance from compare |
| Logging             | Plain text + checkpoint per best-val; no wandb          | Lighter; we don't need dashboards  |

## Files

To create under `rebuttal_exp/ablation/`:

- `cnn_only_model.py`        — `CnnOnly(nn.Module)` returning `(features, logits)`
- `transformer_only_model.py` — `TransformerOnly(nn.Module)` returning `(features, logits)`
- `train_variant.py`         — single training script with `--variant {cnn_only,transformer_only}`
  flag. Imports the data-loading half of `conformer_train_with_svm_data_split.py`
  (or re-implements only the parts it needs); substitutes the model class.
- `evaluate_all_variants.py` — loads the 3 checkpoints, runs each on the
  test set, emits `outputs/ablation_table.csv` and
  `outputs/ablation_confusion.png` (3 panel confusion matrices).

Outputs:

- `outputs/cnn_only_best.pth`
- `outputs/transformer_only_best.pth`
- `outputs/ablation_table.csv`
- `outputs/ablation_confusion.png`
- `outputs/ablation_summary.md` — one paragraph for the report

## Compute budget

Best-model training used 2000 epochs. With patience=30 early stop and
~35k epochs per train, each variant likely converges in 100-200 epochs.
Wall-clock estimate (single GPU): **1-3 hours per variant**, so ~2-6 hours
total. Training proceeds sequentially.

## Risks / Open issues

- `transformer_only`'s 75-sample patch size is heuristic. If it converges
  poorly we can revisit with patches=50 or 100; but for a baseline it's a
  reasonable default and we are not tuning it.
- The full Conformer was trained for far more epochs than the 300-cap on
  variants. To be transparent in the report, we cite the variants'
  early-stop epoch counts so the comparison is honest. If full model
  performance is much higher purely because of training budget, we can
  also re-train the full model with the same 300-epoch cap as a fairer
  "matched-budget" comparison (mention in writeup).
- We will not change the data-loading code in
  `conformer_train_with_svm_data_split.py`. We will import its
  `ConformerTrainer.load_*` methods if possible; otherwise replicate the
  minimum necessary in `train_variant.py`.

## Verification

1. `python train_variant.py --variant cnn_only` runs to early-stop, prints
   final test accuracy, saves `outputs/cnn_only_best.pth`.
2. Same for `transformer_only`.
3. `python evaluate_all_variants.py` produces table + confusion plot.
4. Inspect `ablation_table.csv`: per-class F1 and overall accuracy for all
   three variants. Result should be one of three patterns described in the
   prior brainstorm (full > cnn_only > transformer_only, or with order
   swapped, or full ≈ cnn_only). Whichever it is, we have a clear answer
   to the reviewer.
