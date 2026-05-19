"""
Class Activation Topography (CAT) for EEG-Conformer interpretability.

Hooks Grad-CAM at the first temporal convolution (shallownet[0]) — the only
layer whose output retains the 19-channel dimension — to get a true
per-electrode attribution. Filters to correctly-classified samples per class
and shows an RMS baseline next to the Grad-CAM topography so the figure
reflects class-specific spatial attention rather than raw channel power.

Run from this directory:
    python cat_interpretability.py
"""
import os
import sys

import matplotlib.pyplot as plt
import mne
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
EEG_CONFORMER_DIR = os.path.join(REPO_ROOT, 'EEG-Conformer')
sys.path.insert(0, os.path.join(EEG_CONFORMER_DIR, 'visualization'))

from conformer_model import Conformer
from utils import GradCAM

CHECKPOINT_PATH = os.path.join(EEG_CONFORMER_DIR, 'checkpoints-1', 'best_model.pth')
DATA_DIR = os.path.join(EEG_CONFORMER_DIR, 'results')
OUTPUT_DIR = os.path.join(HERE, 'outputs')

# ds004504 BIDS channels.tsv order. Verified by inspecting
# data/ds004504/sub-*/eeg/*_channels.tsv across multiple subjects.
CHANNEL_NAMES = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz',
]
# Old MCN names that standard_1020 montage doesn't know about → modern names.
CHANNEL_NAME_REMAP = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}

CLASS_NAMES = ['AD', 'CN', 'FTD']  # sklearn LabelEncoder sorts alphabetically
SFREQ = 500.0
EMB_SIZE, DEPTH, N_CLASSES = 40, 6, 3
BATCH_SIZE = 32

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')


class ConformerWrapper(nn.Module):
    """Drop the (features, logits) tuple from Conformer.forward, return only logits."""

    def __init__(self, conformer):
        super().__init__()
        self.conformer = conformer

    def forward(self, x):
        _, logits = self.conformer(x)
        return logits


def load_model():
    model = Conformer(emb_size=EMB_SIZE, depth=DEPTH, n_classes=N_CLASSES)
    state = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    if any(k.startswith('module.') for k in state):
        state = {k.replace('module.', '', 1): v for k, v in state.items()}
    model.load_state_dict(state)
    wrapped = ConformerWrapper(model).to(DEVICE)
    wrapped.eval()
    return wrapped


def build_mne_info(channel_names):
    mapped = [CHANNEL_NAME_REMAP.get(c, c) for c in channel_names]
    info = mne.create_info(ch_names=mapped, sfreq=SFREQ, ch_types='eeg')
    info.set_montage(mne.channels.make_standard_montage('standard_1020'))
    return info, mapped


def compute_cat(model, data, true_labels, preds, target_class):
    """
    Returns (cat_vec[19], rms_vec[19], n) for samples where the model
    correctly predicted target_class.
    """
    mask = (true_labels == target_class) & (preds == target_class)
    data_c = data[mask].astype(np.float32)
    n = data_c.shape[0]
    print(f'  {CLASS_NAMES[target_class]} (class {target_class}): '
          f'{n} correctly-classified samples')

    cam_engine = GradCAM(
        model=model,
        target_layers=[model.conformer[0].shallownet[0]],
        reshape_transform=None,
        use_cuda=(DEVICE.type == 'cuda'),
    )

    all_cam = np.empty((n, 19, 1000), dtype=np.float32)
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        batch = torch.as_tensor(data_c[start:end], dtype=torch.float32)
        batch = Variable(batch, requires_grad=True).to(DEVICE)
        cam_batch = cam_engine(input_tensor=batch, target_category=target_class)
        all_cam[start:end] = cam_batch
        if (start // BATCH_SIZE) % 20 == 0:
            print(f'    {end}/{n}')

    cat_vec = all_cam.mean(axis=(0, 2))                       # (19,)
    rms_vec = np.sqrt((data_c[:, 0] ** 2).mean(axis=(0, 2)))  # (19,)
    return cat_vec, rms_vec, n


def plot_per_class(cat_dict, counts, info, mapped_names, output_path):
    """
    One Grad-CAM topomap per class. vlim autoscaled to each class's actual
    range so the spatial variation is visible (CAM values are tightly
    clustered post per-sample normalisation, so a 0-anchored colorbar
    flattens the display).

    The RMS baseline was dropped because the input data was z-scored
    per-channel during training, equalising between-channel power. Any
    per-class differentiation in Grad-CAM must therefore come from the
    model's learned weights, not from channel power — making the RMS
    comparison redundant in this regime.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for col, c in enumerate([0, 1, 2]):
        ax = axes[col]
        vec = cat_dict[c]
        # Centre the colormap on the actual data range so within-class
        # spatial structure is visible.
        vmin, vmax = vec.min(), vec.max()
        im, _ = mne.viz.plot_topomap(
            vec, info, axes=ax, show=False, cmap='Reds', res=512,
            names=mapped_names, vlim=(vmin, vmax),
        )
        ax.set_title(f'{CLASS_NAMES[c]}  (n={counts[c]})', fontsize=14)
        cbar = fig.colorbar(im, ax=ax, shrink=0.75)
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        'Per-class Grad-CAM topography (hook at first temporal conv, '
        'correctly-classified samples)',
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {output_path}')


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print('Loading data...')
    data = np.load(os.path.join(DATA_DIR, 'test_data.npy'))
    true_labels = np.load(os.path.join(DATA_DIR, 'test_true_labels.npy'))
    preds = np.load(os.path.join(DATA_DIR, 'test_predictions.npy'))
    print(f'  data: {data.shape}, labels: {true_labels.shape}, preds: {preds.shape}')

    print('Loading model...')
    model = load_model()

    info, mapped_names = build_mne_info(CHANNEL_NAMES)

    cat_dict, rms_dict, counts = {}, {}, {}
    print('Computing CAT per class...')
    for c in range(N_CLASSES):
        cat_vec, rms_vec, n = compute_cat(model, data, true_labels, preds, c)
        cat_dict[c] = cat_vec
        rms_dict[c] = rms_vec
        counts[c] = n

    plot_per_class(cat_dict, counts, info, mapped_names,
                   os.path.join(OUTPUT_DIR, 'cat_per_class.png'))

    np.savez(
        os.path.join(OUTPUT_DIR, 'cat_scores.npz'),
        channel_names=np.array(CHANNEL_NAMES),
        class_names=np.array(CLASS_NAMES),
        cat_AD=cat_dict[0], cat_CN=cat_dict[1], cat_FTD=cat_dict[2],
        rms_AD=rms_dict[0], rms_CN=rms_dict[1], rms_FTD=rms_dict[2],
        n_AD=counts[0], n_CN=counts[1], n_FTD=counts[2],
    )
    print(f'  saved: {os.path.join(OUTPUT_DIR, "cat_scores.npz")}')


if __name__ == '__main__':
    main()
