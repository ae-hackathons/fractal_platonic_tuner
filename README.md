# Fractal Platonic Tuner

A linear map from a frozen EEG foundation model (`facebook/universal-brain-base`) into a frozen LLM's system prompt (`Qwen/Qwen3-0.6B`), with zero fine-tuning on either model.

**[Interactive 3D replay](https://ae-hackathons.github.io/fractal_platonic_tuner/fractal-platonic-tuner.html)** | **[Live chat demo](https://fractal-platonic-tuner.up.railway.app)** | **[Write-up](lesswrong_draft.md)**

![The replay's opening slide, with the question the project asks and the alignment question behind it](docs/replay.png)

![The pipeline: EEG, a frozen brain encoder, the trained Ridge W, and four soft tokens written into Qwen3's input embeddings](docs/architecture.png)

![The live chat demo: pick a preset state or a real EEG recording, type a prompt, and compare the replies](docs/chat.png)

The method follows FRACTAL's Platonic Keys, which carry image and video representations into Qwen3 with a ridge map. Their keys enter at layer 7. Ours enter at layer 0, the input embeddings.

## Key findings (N = 10 unseen subjects)

| Question | Result | Verdict |
|---|---|---|
| Does linear EEG decoding generalize to unseen brains? | **0.804 AUC** vs. 0.544 shuffled (beats 200 of 200 permutations) | **Works** |
| Does Qwen3-0.6B react when the soft tokens land clearly? | About 3x the simplifying phrases (1.51 vs. 0.46 per reply), even with adaptation instructions off | **Works** |
| Does end-to-end free-form steering beat the scrambled control? | Simplifying phrases +0.16 [−0.14, +0.54]; reading grade −0.45 [−1.00, +0.01] | **Null at N=10** |
| Do frozen soft tokens encode semantics or lexical cues? | **0.87 to 0.90 AUC** on the exact training words, **0.47 AUC** (chance) on synonyms | **Brittle lexical matching** |

**Why this matters for alignment:** Because binary EEG labels map to two fixed text anchors, the bridge is mathematically a 1D fader (`a + s(b - a)`): only one number per recording reaches the model. The synonym collapse shows that a frozen small LLM treats linearly interpolated soft tokens as surface-level lexical triggers rather than an abstract user state.

How to read the table: row 2 groups replies by which words the soft tokens sit nearest, across the trained and scrambled maps together. Row 4 is a within-person AUC on 140 windows, tested with two rewordings.

## Quickstart and verification

**Verify all counts and rankings locally (no model download needed):**

```bash
python3 audit.py
```

**Run the interactive chat app locally (uses precomputed `mindbridge_tokens.npz`):**

```bash
pip install -r requirements-railway.txt
streamlit run streamlit_app.py
```

**Open the 3D replay offline:**
Open `docs/fractal-platonic-tuner.html` in any browser.

## Repository map

- `docs/fractal-platonic-tuner.html`: self-contained 3D brain-to-LLM replay for all 10 held-out subjects, with a guided "How it works" tour (arrow keys step through it)
- `pipeline/eegmat_bridge.py`: ridge regression bridge (trained on 26 subjects, tested on 10) and scrambled control
- `pipeline/eval_eeg.py`: 700-reply evaluation harness across rest, arithmetic and scrambled controls
- `results/`: every generated reply and the summary plots
- `streamlit_app.py`, `radio/server.py`: interactive chat UIs (Streamlit for Railway, the original state radio for local use)
- `audit.py`: rechecks file hashes and recomputes the main counts from saved outputs
- `analysis/`: wording sensitivity probes, calibration checks and saved reply archives
- `archive/`: early pilots (`ds007262`, the synthetic smoke test, and a mock email detour), not part of the result

## Credits and license

- **EEG data:** PhysioNet EEGMAT (Zyma et al., 2019), Open Data Commons Attribution License v1.0.
- **Brain encoder:** `facebook/universal-brain-base` (CC BY-NC 4.0). Because this demo uses outputs from a non-commercial model, this repository is strictly non-commercial.
- **Language model:** `Qwen/Qwen3-0.6B`.
