# Rebuttal Experiment — CAT Interpretability for EEG-Conformer

Per-electrode Grad-CAM topography supporting the claim "model attention
aligns with AD/FTD clinical literature". Differs from
`EEG-Conformer/visualization/CAT.py` in four key ways:

1. Hooks at `shallownet[0]` (first temporal conv) so the CAM retains the
   19-channel axis. The original hooks the last Transformer block, whose
   output has the channel dimension collapsed by the `(19, 1)` spatial conv
   — any per-channel pattern there comes from the input signal, not the
   model's attribution.
2. Class label mapping fixed: `0=AD, 1=CN, 2=FTD` (sklearn `LabelEncoder`
   sorts alphabetically — the original's `0=AD, 1=FTD, 2=CN` was wrong).
3. Channel order set to the Nihon Kohden / ds004504 dataset order rather
   than the original's hardcoded re-ordering. Verify with
   `verify_channel_order.py` before trusting the figure.
4. Samples filtered to correctly-classified per class, with an RMS
   baseline shown next to each Grad-CAM topography to rule out the
   "model just picks high-signal channels" alternative explanation.

## Run

```bash
cd rebuttal_exp
python verify_channel_order.py   # alpha topography sanity check
python cat_interpretability.py   # main 3×2 figure
```

Outputs are written to `outputs/`.
