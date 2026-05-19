"""
Sanity-check the assumed channel order in cat_interpretability.py.

Eyes-closed / resting EEG has a strong alpha (8-12 Hz) rhythm at posterior
electrodes (O1, O2, Pz). Since the test data was z-scored per channel,
absolute power is normalised away, but the *relative* alpha fraction
(alpha / total per channel) is preserved and should still show posterior
dominance.

If the output topography shows the hot spot anywhere but the back of the
scalp, the CHANNEL_NAMES list in cat_interpretability.py is wrong and the
main figure would map values to incorrect scalp positions.

Run from this directory:
    python verify_channel_order.py
"""
import os
import sys

import matplotlib.pyplot as plt
import mne
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
EEG_CONFORMER_DIR = os.path.join(REPO_ROOT, 'EEG-Conformer')

CHANNEL_NAMES = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz',
]
CHANNEL_NAME_REMAP = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
SFREQ = 500.0
ALPHA_BAND = (8.0, 12.0)
N_USE = 1000

OUTPUT_DIR = os.path.join(HERE, 'outputs')
DATA_PATH = os.path.join(EEG_CONFORMER_DIR, 'results', 'test_data.npy')


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = np.load(DATA_PATH)  # (N, 1, 19, 1000)
    if data.shape[0] > N_USE:
        rng = np.random.default_rng(42)
        idx = rng.choice(data.shape[0], N_USE, replace=False)
        data = data[idx]
    print(f'Using {data.shape[0]} samples.')

    x = data[:, 0, :, :]  # (N, 19, T)
    T = x.shape[-1]
    psd = np.abs(np.fft.rfft(x, axis=-1)) ** 2  # (N, 19, F)
    freqs = np.fft.rfftfreq(T, 1.0 / SFREQ)
    alpha_mask = (freqs >= ALPHA_BAND[0]) & (freqs <= ALPHA_BAND[1])
    alpha_power = psd[:, :, alpha_mask].sum(axis=-1)
    total_power = psd.sum(axis=-1) + 1e-12
    rel_alpha = (alpha_power / total_power).mean(axis=0)  # (19,)

    mapped = [CHANNEL_NAME_REMAP.get(c, c) for c in CHANNEL_NAMES]
    info = mne.create_info(ch_names=mapped, sfreq=SFREQ, ch_types='eeg')
    info.set_montage(mne.channels.make_standard_montage('standard_1020'))

    fig, ax = plt.subplots(figsize=(6, 5))
    im, _ = mne.viz.plot_topomap(
        rel_alpha, info, axes=ax, show=False, cmap='Reds', res=512,
        names=mapped,
    )
    ax.set_title(
        'Relative alpha (8-12 Hz) power per channel\n'
        '(expected to peak at O1/O2/Pz if channel order is correct)'
    )
    fig.colorbar(im, ax=ax, shrink=0.7)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'alpha_topography.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}')

    order = np.argsort(rel_alpha)[::-1]
    print('Top-5 channels by relative alpha power:')
    for i in order[:5]:
        print(f'  {CHANNEL_NAMES[i]} ({mapped[i]}): {rel_alpha[i]:.4f}')


if __name__ == '__main__':
    main()
