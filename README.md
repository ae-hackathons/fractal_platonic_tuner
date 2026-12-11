# MindBridge

Can a frozen language model be handed a person's cognitive state straight from their EEG?
A ridge regression maps the output of a frozen EEG model (`facebook/universal-brain-base`) into four
vectors in the system prompt of a frozen `Qwen/Qwen3-0.6B`.

The write-up is in [lesswrong_draft.md](lesswrong_draft.md). Short version: the linear map tells rest
from mental arithmetic on 10 unseen people (AUC 0.80, scrambled control 0.54), the language model reacts
when the state arrives in a readable form, and the full chain from EEG to a changed reply does not beat
the scrambled control with 10 people.

## Try the demo

```
pip install -r requirements-railway.txt
streamlit run streamlit_app.py
```

It needs only the files in this repo plus the Qwen3-0.6B download. All brain-derived inputs are
precomputed in `mindbridge_tokens.npz`.

## Reproduce the results

These steps need the full environment (`universal-brain`, `mne`, `scikit-learn`, `textstat`, `matplotlib`).

1. Download PhysioNet EEGMAT 1.0.0 into `data/eegmat/` (not included here).
2. `python extract_eegmat.py` turns the recordings into `registers_eegmat.npz` (included, so you can skip steps 1 and 2).
3. `python eegmat_bridge.py` trains the translator and prints the decoding numbers.
4. `python eval_eeg.py --average` runs the 700-reply evaluation and writes `eval_eeg_avg.csv` and the two plots.
5. `python export_tokens.py` rebuilds `mindbridge_tokens.npz` for the demo.

`radio/` is the original local version of the demo. `phase1_smoke.py`, `extract_real.py`, `decode_real.py`
and `llm_real.py` are earlier passes on synthetic data and on OpenNeuro ds007262.

## Licences

- EEG data: Zyma et al. (2019), PhysioNet EEGMAT, Open Data Commons Attribution License v1.0.
- Brain model weights: CC BY-NC 4.0, so this project is non-commercial.
