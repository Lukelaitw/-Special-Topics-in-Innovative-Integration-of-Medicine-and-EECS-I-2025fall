"""
One-time data preparation: load ds004504 raw .set files, segment into 2-second
windows, per-channel z-score, stratified split with random_state=42 (matching
the protocol used to train best_model.pth), save train/val/test .npy.

Runs once, then train_variant.py reuses the cached splits.

Splits target: 30 / 31 / 27 subjects (train / val / test), random_state=42,
test_size=27/88 then 31/61 — copied verbatim from
EEG-Conformer/conformer_train_with_svm_data_split.py:load_all_data().
"""
import os
import time

import mne
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from scipy import signal as sp_signal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))  # .../<project>/
DATASET_DIR = os.path.join(REPO_ROOT, 'data', 'ds004504')
OUTPUT_DIR = os.path.join(HERE, 'outputs', 'data')

WINDOW_LEN_S = 2.0
TARGET_SFREQ = 500
N_CHANNELS = 19
TARGET_TP = 1000


def load_subject(subject_id: int):
    sid = f'sub-{subject_id:03d}'

    participants = pd.read_csv(os.path.join(DATASET_DIR, 'participants.tsv'), delimiter='\t')
    row = participants[participants['participant_id'] == sid]
    if row.empty:
        return None, None
    group = row['Group'].iloc[0]

    set_file = os.path.join(DATASET_DIR, 'derivatives', sid, 'eeg', f'{sid}_task-eyesclosed_eeg.set')
    if not os.path.exists(set_file):
        set_file = os.path.join(DATASET_DIR, sid, 'eeg', f'{sid}_task-eyesclosed_eeg.set')
    if not os.path.exists(set_file):
        return None, None

    raw = mne.io.read_raw_eeglab(set_file, preload=True, verbose=False)
    if raw.info['sfreq'] != TARGET_SFREQ:
        raw.resample(TARGET_SFREQ, verbose=False)

    picks = mne.pick_types(raw.info, meg=False, eeg=True, eog=False, stim=False, exclude='bads')
    if len(picks) > N_CHANNELS:
        picks = picks[:N_CHANNELS]
    elif len(picks) < N_CHANNELS:
        return None, None

    events = mne.make_fixed_length_events(raw, duration=WINDOW_LEN_S, overlap=0.0)
    epochs = mne.Epochs(raw, events, tmin=0, tmax=WINDOW_LEN_S - 1/TARGET_SFREQ,
                        picks=picks, preload=True, baseline=None, verbose=False)
    data = epochs.get_data()  # (n_trials, n_channels, T)

    if data.shape[2] != TARGET_TP:
        if data.shape[2] > TARGET_TP:
            data = data[:, :, :TARGET_TP]
        else:
            data = np.stack([sp_signal.resample(t, TARGET_TP, axis=1) for t in data])

    if data.shape[1] != N_CHANNELS:
        return None, None
    return data, group


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    participants = pd.read_csv(os.path.join(DATASET_DIR, 'participants.tsv'), delimiter='\t')
    n_subj = len(participants)
    print(f'Loading {n_subj} subjects from {DATASET_DIR}')

    t0 = time.time()
    all_X, all_y = [], []
    for idx, row in participants.iterrows():
        sid = int(row['participant_id'].replace('sub-', ''))
        data, group = load_subject(sid)
        if data is None:
            print(f'  sub-{sid:03d}: failed')
            continue
        all_X.append(data)
        all_y.extend([group] * data.shape[0])
        if (idx + 1) % 10 == 0:
            print(f'  loaded {idx+1}/{n_subj}, total trials so far: {sum(x.shape[0] for x in all_X)}')

    X = np.concatenate(all_X, axis=0)
    y = np.array(all_y)
    print(f'Total: X={X.shape}, y unique={dict(zip(*np.unique(y, return_counts=True)))}')
    print(f'Raw-load wall time: {time.time() - t0:.1f}s')

    # per-channel z-score across all samples
    print('Z-scoring per channel across all samples...')
    Xn = np.zeros_like(X)
    for c in range(X.shape[1]):
        ch = X[:, c, :]
        m, s = ch.mean(), ch.std()
        Xn[:, c, :] = (ch - m) / s if s > 0 else ch
    X = Xn

    # encode labels (LabelEncoder sorts alphabetically: A→0, C→1, F→2)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    print(f'Class encoding: {dict(zip(le.classes_, range(len(le.classes_))))}')
    print(f'Class counts (encoded): {dict(zip(le.classes_, np.bincount(y_enc)))}')

    # split: 30/31/27 subjects in original; here at trial level
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y_enc, test_size=27/88, random_state=42, stratify=y_enc,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=31/61, random_state=42, stratify=y_tv,
    )
    print(f'Splits: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}')

    # expand to (N, 1, C, T)
    for name, arr_x, arr_y in [
        ('train', X_train, y_train),
        ('val',   X_val,   y_val),
        ('test',  X_test,  y_test),
    ]:
        x_out = np.expand_dims(arr_x, axis=1).astype(np.float32)
        np.save(os.path.join(OUTPUT_DIR, f'{name}_data.npy'), x_out)
        np.save(os.path.join(OUTPUT_DIR, f'{name}_labels.npy'), arr_y.astype(np.int64))
        print(f'  saved {name}_data.npy {x_out.shape}, {name}_labels.npy')

    np.save(os.path.join(OUTPUT_DIR, 'le_classes.npy'), le.classes_)
    print(f'  saved le_classes.npy {list(le.classes_)}')


if __name__ == '__main__':
    main()
