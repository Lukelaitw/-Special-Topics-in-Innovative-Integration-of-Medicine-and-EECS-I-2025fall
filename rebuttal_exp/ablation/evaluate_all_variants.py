"""
Load all three trained variants and compare on the test set.

Outputs:
  - outputs/ablation_table.csv  (one row per variant: acc, per-class F1, params)
  - outputs/ablation_confusion_{full,cnn_only,transformer_only}.png
  - outputs/ablation_summary.md (paste-ready paragraph for the report)
"""
import csv
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'interpretability'))

from cnn_only_model import CnnOnly
from transformer_only_model import TransformerOnly
from conformer_model import Conformer

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(HERE, 'outputs', 'data'))
OUTPUT_DIR = os.environ.get('OUTPUT_DIR', os.path.join(HERE, 'outputs'))

VARIANT_CKPTS = {
    'full': os.path.join(OUTPUT_DIR, 'full_best.pth'),
    'cnn_only': os.path.join(OUTPUT_DIR, 'cnn_only_best.pth'),
    'transformer_only': os.path.join(OUTPUT_DIR, 'transformer_only_best.pth'),
}
CLASS_NAMES = ['AD', 'CN', 'FTD']  # alphabetic LE: A→0, C→1, F→2


def build_model(variant, device):
    if variant == 'full':
        m = Conformer(emb_size=40, depth=6, n_classes=3)
    elif variant == 'cnn_only':
        m = CnnOnly(emb_size=40, n_classes=3)
    else:
        m = TransformerOnly(emb_size=40, depth=6, n_classes=3)
    return m.to(device).eval()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_test = np.load(os.path.join(DATA_DIR, 'test_data.npy'))
    y_test = np.load(os.path.join(DATA_DIR, 'test_labels.npy'))
    print(f'test: X={X_test.shape}, y unique={np.unique(y_test, return_counts=True)}')

    rows = []

    for variant in ['full', 'cnn_only', 'transformer_only']:
        ckpt = VARIANT_CKPTS[variant]
        if not os.path.exists(ckpt):
            print(f'  skip {variant}: no checkpoint at {ckpt}')
            continue
        model = build_model(variant, device)
        state = torch.load(ckpt, map_location=device)
        if any(k.startswith('module.') for k in state):
            state = {k.replace('module.', '', 1): v for k, v in state.items()}
        model.load_state_dict(state)

        preds = []
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(X_test), 64):
                xb = torch.from_numpy(X_test[i:i+64]).float().to(device)
                _, logits = model(xb)
                preds.append(logits.argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        infer_t = time.time() - t0

        acc = (preds == y_test).mean()
        report = classification_report(y_test, preds, target_names=CLASS_NAMES,
                                       output_dict=True, zero_division=0)
        n_params = sum(p.numel() for p in model.parameters())

        rows.append({
            'variant': variant,
            'accuracy': round(acc, 4),
            'f1_AD': round(report['AD']['f1-score'], 4),
            'f1_CN': round(report['CN']['f1-score'], 4),
            'f1_FTD': round(report['FTD']['f1-score'], 4),
            'macro_f1': round(report['macro avg']['f1-score'], 4),
            'n_params': n_params,
            'infer_sec': round(infer_t, 2),
        })

        cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        annot = np.array([[f'{cm[i, j]}\n{cm_norm[i, j]:.2%}'
                           for j in range(3)] for i in range(3)])
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm_norm, annot=annot, fmt='', cmap='Blues',
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    ax=ax, cbar_kws={'label': 'Percentage'}, vmin=0, vmax=1)
        ax.set_title(f'{variant}\n(acc={acc:.3f})',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, f'ablation_confusion_{variant}.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    csv_path = os.path.join(OUTPUT_DIR, 'ablation_table.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    # Summary markdown
    md_lines = ['# Ablation results (test set)\n']
    md_lines.append('| Variant | Acc | F1 AD | F1 CN | F1 FTD | Macro F1 | Params |')
    md_lines.append('|---|---|---|---|---|---|---|')
    for r in rows:
        md_lines.append(
            f"| {r['variant']} | {r['accuracy']:.3f} | {r['f1_AD']:.3f} | "
            f"{r['f1_CN']:.3f} | {r['f1_FTD']:.3f} | {r['macro_f1']:.3f} | "
            f"{r['n_params']:,} |"
        )
    with open(os.path.join(OUTPUT_DIR, 'ablation_summary.md'), 'w') as f:
        f.write('\n'.join(md_lines) + '\n')

    print('\n'.join(md_lines))
    print(f'\nSaved: {csv_path}, ablation_confusion_{{full,cnn_only,transformer_only}}.png, ablation_summary.md')


if __name__ == '__main__':
    main()
