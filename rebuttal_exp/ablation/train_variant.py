"""
Train one ablation variant (cnn_only / transformer_only / full).

Optimisations over the first cut:
- Train data preloaded to GPU (≈ 900 MB) so per-batch CPU→GPU transfer is gone.
- Per-class GPU tensors precomputed once so interaug doesn't fancy-index the
  whole train set on every batch (the first cut spent ~3 TB / epoch on
  numpy copy and ran at 0% GPU util).
- batch_size = 16 (matches the full Conformer's effective batch of
  batch=4 × grad-accum=4) without grad accumulation, so 4× fewer iters
  per epoch with the same statistics.
- Validation loop on GPU at batch=256.

Usage:
    python train_variant.py --variant {cnn_only,transformer_only,full}
                            [--epochs 300] [--patience 30] [--smoke]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'interpretability'))

from cnn_only_model import CnnOnly
from transformer_only_model import TransformerOnly
from conformer_model import Conformer

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(HERE, 'outputs', 'data'))
OUTPUT_DIR = os.environ.get('OUTPUT_DIR', os.path.join(HERE, 'outputs'))
N_CHANNELS = 19
TARGET_TP = 1000
N_CLASSES = 3
EMB_SIZE = 40
DEPTH = 6
LR = 2e-4
BETAS = (0.5, 0.999)
BATCH_SIZE = 4
GRAD_ACCUM = 4         # eff batch = BATCH_SIZE * GRAD_ACCUM = 16, matches production
VAL_BATCH = 256

VARIANTS = {
    'cnn_only': CnnOnly,
    'transformer_only': TransformerOnly,
    'full': Conformer,
}


def interaug_gpu(per_class_data, n_classes, n_channels, T, max_aug, device):
    """Segmentation-and-Reconstruction augmentation entirely on GPU using
    precomputed per-class tensors. Mirrors the numpy version in
    EEG-Conformer/conformer_train_with_svm_data_split.py but without per-batch
    copies of the whole training set."""
    segment_length = T // 8
    samples_per_class = max(1, max_aug // n_classes)
    aug_data_list, aug_label_list = [], []
    for c in range(n_classes):
        tmp = per_class_data[c]                     # (Nc, 1, C, T) on device
        if tmp.shape[0] == 0:
            continue
        out = torch.zeros((samples_per_class, 1, n_channels, T),
                          dtype=tmp.dtype, device=device)
        # Vectorised over (ri, rj): pick segment idx independently for each
        # (sample, segment) cell.
        rand_idx = torch.randint(0, tmp.shape[0],
                                 (samples_per_class, 8), device=device)
        for rj in range(8):
            s, e = rj * segment_length, (rj + 1) * segment_length
            picks = rand_idx[:, rj]                 # (samples_per_class,)
            out[:, :, :, s:e] = tmp[picks, :, :, s:e]
        aug_data_list.append(out)
        aug_label_list.append(torch.full((samples_per_class,), c,
                                         dtype=torch.long, device=device))

    if not aug_data_list:
        return (torch.empty((0, 1, n_channels, T), device=device),
                torch.empty((0,), dtype=torch.long, device=device))
    aug_data = torch.cat(aug_data_list, 0)
    aug_label = torch.cat(aug_label_list, 0)
    perm = torch.randperm(aug_data.shape[0], device=device)
    aug_data = aug_data[perm][:max_aug]
    aug_label = aug_label[perm][:max_aug]
    return aug_data, aug_label


def validate(model, X_val, y_val, device, batch=VAL_BATCH):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for i in range(0, X_val.shape[0], batch):
            xb = X_val[i:i+batch]
            yb = y_val[i:i+batch]
            _, logits = model(xb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += yb.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=list(VARIANTS))
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'variant={args.variant} device={device} epochs={args.epochs} '
          f'patience={args.patience} batch={BATCH_SIZE} grad_accum={GRAD_ACCUM} '
          f'(eff_batch={BATCH_SIZE * GRAD_ACCUM})')

    # Load splits & move to GPU
    Xn_train = np.load(os.path.join(DATA_DIR, 'train_data.npy'))
    yn_train = np.load(os.path.join(DATA_DIR, 'train_labels.npy'))
    Xn_val = np.load(os.path.join(DATA_DIR, 'val_data.npy'))
    yn_val = np.load(os.path.join(DATA_DIR, 'val_labels.npy'))

    if args.smoke:
        rng = np.random.default_rng(0)
        idx_t = rng.choice(len(Xn_train), 400, replace=False)
        idx_v = rng.choice(len(Xn_val), 200, replace=False)
        Xn_train, yn_train = Xn_train[idx_t], yn_train[idx_t]
        Xn_val, yn_val = Xn_val[idx_v], yn_val[idx_v]
        args.epochs = 3
        args.patience = 5

    X_train = torch.from_numpy(Xn_train).float().to(device)
    y_train = torch.from_numpy(yn_train).long().to(device)
    X_val = torch.from_numpy(Xn_val).float().to(device)
    y_val = torch.from_numpy(yn_val).long().to(device)
    print(f'train={tuple(X_train.shape)} val={tuple(X_val.shape)} '
          f'(GPU mem after load)')

    per_class_data = {c: X_train[y_train == c] for c in range(N_CLASSES)}
    for c in range(N_CLASSES):
        print(f'  class {c}: {per_class_data[c].shape[0]} samples')

    ModelCls = VARIANTS[args.variant]
    kw = {'emb_size': EMB_SIZE, 'n_classes': N_CLASSES}
    if args.variant in ('full', 'transformer_only'):
        kw['depth'] = DEPTH
    model = ModelCls(**kw).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'params: {n_params:,}')

    optim = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS)
    criterion = nn.CrossEntropyLoss()

    best_val = 0.0
    best_epoch = -1
    no_improve = 0
    ckpt_path = os.path.join(OUTPUT_DIR, f'{args.variant}_best.pth')
    log_path = os.path.join(OUTPUT_DIR, f'{args.variant}_log.txt')
    log_f = open(log_path, 'a')
    log_f.write(f'\n=== run start {time.strftime("%Y-%m-%d %H:%M:%S")} '
                f'variant={args.variant} ===\n')

    t_start = time.time()
    n_train = X_train.shape[0]

    for epoch in range(args.epochs):
        model.train()
        t_ep = time.time()
        perm = torch.randperm(n_train, device=device)
        loss_sum, n_batches = 0.0, 0
        optim.zero_grad()
        for i, start in enumerate(range(0, n_train, BATCH_SIZE)):
            idx = perm[start:start + BATCH_SIZE]
            x = X_train[idx]
            y = y_train[idx]
            x_aug, y_aug = interaug_gpu(
                per_class_data, N_CLASSES, N_CHANNELS, TARGET_TP,
                max_aug=max(1, BATCH_SIZE // 2), device=device,
            )
            if x_aug.shape[0] > 0:
                x = torch.cat([x, x_aug], 0)
                y = torch.cat([y, y_aug], 0)
            _, logits = model(x)
            loss = criterion(logits, y) / GRAD_ACCUM
            loss.backward()
            if (i + 1) % GRAD_ACCUM == 0:
                optim.step()
                optim.zero_grad()
            loss_sum += loss.item() * GRAD_ACCUM
            n_batches += 1
        # flush remaining gradients if last batch wasn't on accum boundary
        if n_batches % GRAD_ACCUM != 0:
            optim.step()
            optim.zero_grad()

        val_acc = validate(model, X_val, y_val, device)
        msg = (f'epoch {epoch+1:3d}/{args.epochs}  loss={loss_sum/n_batches:.4f}  '
               f'val={val_acc:.4f}  best={best_val:.4f}  dt={time.time()-t_ep:.1f}s')
        print(msg, flush=True)
        log_f.write(msg + '\n'); log_f.flush()

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch + 1
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f'Early stop at epoch {epoch+1}')
                break

    total = time.time() - t_start
    summary = (f'\n=== run done. best_val={best_val:.4f} at epoch {best_epoch}, '
               f'total {total:.1f}s ({total/60:.1f} min) ===\n')
    print(summary); log_f.write(summary); log_f.close()


if __name__ == '__main__':
    main()
