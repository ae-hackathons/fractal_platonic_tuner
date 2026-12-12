# MindBridge: a linear map from a frozen brain model into a frozen LLM's prompt

**Bottom line.** A plain ridge regression can read "resting" versus "doing mental arithmetic" from the
EEG of 10 people it never saw (AUC 0.80, scrambled-label control 0.54, 0 of 200 scrambles as good), and a
frozen `Qwen/Qwen3-0.6B` does change its replies when that state reaches it in a readable form. **But the
full chain, from EEG to a changed reply, does not beat the scrambled control with 10 people.** The
translator only labels 5 of 10 arithmetic recordings as overwhelmed, so the signal the language model
receives is too weak for a between-condition difference to show.

![Simplifying phrases per reply, by condition, for the 10 held-out people](eval_adaptation_avg.png)

This is a hackathon pilot: one dataset (PhysioNet EEGMAT, 36 people), one small language model, 700
generated replies. The full write-up, with example replies and every interval, is in
[lesswrong_draft.md](lesswrong_draft.md).

## Question

Can a frozen language model be handed a person's cognitive state straight from their EEG, with nothing
trained except a linear map?

The setup: `facebook/universal-brain-base` (frozen) turns 8 seconds of EEG into 4 register vectors. A
`Ridge(alpha=10)` maps them to 4 soft tokens, which are spliced into the system prompt of Qwen3-0.6B
(frozen). The map is trained on 26 people and tested on the other 10.

## Results

All numbers are for the 10 held-out people, with each recording averaged over its windows before
translation.

**1. Decoding generalises to new people.**

| | AUC |
|---|---|
| Rest versus arithmetic, per 8 second window | 0.80 |
| Same, labels scrambled | 0.54 |
| Best of 200 scrambles | 0.67 |

9 of 10 people sit closer to "overwhelmed" during arithmetic than during their own rest.

**2. The language model reacts when the state comes through.** Replies grouped by what the soft tokens
read as, not by which recording they came from:

| | Reads as overwhelmed | Reads as calm |
|---|---|---|
| Simplifying phrases per reply, state only | 1.51 | 0.46 |
| Simplifying phrases per reply, told to adapt | 1.96 | 0.66 |
| Reading grade, told to adapt | 6.28 | 7.70 |

The model's reasoning mentions the user's state in 73 to 81% of replies with the state alone, against 22%
with no state.

**3. End to end, arithmetic does not clear the control.** Mean difference across people, 95% interval:

| | Arithmetic minus scrambled control |
|---|---|
| Simplifying phrases, told to adapt | 0.16 [−0.14, 0.54] |
| Simplifying phrases, state only | 0.25 [−0.05, 0.55] |
| Reading grade, told to adapt | −0.45 [−1.00, 0.01] |

**4. An unplanned lead.** Reply length does separate arithmetic from the control: 18.8 more words with the
state alone [10.9, 27.6], and 13.5 fewer when told to adapt [−21.1, −5.3]. This measure was not chosen in
advance, so it is a lead to test, not a result.

## Demos

- **3D demo**: [docs/index.html](docs/index.html), one self-contained file. Download and open it in a browser.
- **Chat demo**: `streamlit_app.py`. Pick a preset state or a real held-out person's EEG, then compare replies.

```
pip install -r requirements-railway.txt
streamlit run streamlit_app.py
```

The chat demo needs only this repo plus the Qwen3-0.6B download. All brain-derived inputs are precomputed
in `mindbridge_tokens.npz`.

## Contents

| Path | What it is |
|---|---|
| `lesswrong_draft.md` | The write-up |
| `extract_eegmat.py` | EEG recordings to brain-model registers (`registers_eegmat.npz`, included) |
| `eegmat_bridge.py` | Trains the translator and prints the decoding numbers |
| `eval_eeg.py`, `eval_plots.py` | The 700-reply evaluation and its two plots |
| `eval_eeg_avg.csv` | Every reply from the averaged run |
| `export_tokens.py` | Builds `mindbridge_tokens.npz` for the demos |
| `streamlit_app.py`, `Dockerfile`, `railway.json` | The chat demo and its deployment |
| `radio/` | The first local version of the demo |
| `docs/index.html` | The 3D demo |
| `Neon-handoff.md` | Review handoff notes |
| `phase1_smoke.py`, `extract_real.py`, `decode_real.py`, `llm_real.py` | Earlier passes on synthetic data and on OpenNeuro ds007262 |

## Reproduce

These steps need the full environment (`universal-brain`, `mne`, `scikit-learn`, `textstat`, `matplotlib`).

1. Download PhysioNet EEGMAT 1.0.0 into `data/eegmat/` (not included here).
2. `python extract_eegmat.py` writes `registers_eegmat.npz`. The file is included, so steps 1 and 2 can be skipped.
3. `python eegmat_bridge.py` trains the translator and prints the decoding numbers.
4. `python eval_eeg.py --average` runs the evaluation and writes `eval_eeg_avg.csv` and the two plots.
5. `python export_tokens.py` rebuilds `mindbridge_tokens.npz`.

## Limits

- 10 test people. The intervals above are wide, and a real effect of this size could be missed.
- Rest and arithmetic are separate recordings per person. Rest was recorded with eyes closed (Zyma et al.,
  2019); the paper does not state this for arithmetic, so part of the decoding could be eye state.
- One language model, one prompt wording, one phrase list for "simplifying".

## Licences

- EEG data: Zyma et al. (2019), PhysioNet EEGMAT, Open Data Commons Attribution License v1.0.
- Brain model weights: CC BY-NC 4.0, so this project is non-commercial.
