"""Export the soft tokens the Fractal Platonic Tuner Streamlit app needs, so the deployed app never
loads the brain model, mne or the EEG recordings.

Writes mindbridge_tokens.npz:
  preset_names (9,)            the dial's named states
  preset_tokens (9, 4, 1024)   their four word vectors, each scaled to a normal word's length
  people (10,)                 EEGMAT subject numbers the translator never trained on
  kinds (3,)                   rest, arithmetic, shuffled
  eeg_tokens (10, 3, 4, 1024)  the translator's output averaged over each whole recording
  eeg_reads (10, 3)            the real words nearest to the two state tokens
  eeg_position (10, 3)         0 = the calm phrase, 1 = the overwhelmed phrase

Run from the repo root:  .venv/bin/python pipeline/export_tokens.py
"""
import sys
import numpy as np
sys.path.insert(0, "radio")
import server

people, kinds = sorted(server.REAL_AVG), ["rest", "arithmetic", "shuffled"]
cell = lambda key: np.array([[server.REAL_AVG[p][k][key] for k in kinds] for p in people])
np.savez_compressed(
    "mindbridge_tokens.npz",
    preset_names=np.array([name for name, *_ in server.STATIONS]),
    preset_tokens=np.stack([server.soft_tokens(i).cpu().numpy() for i in range(len(server.STATIONS))]).astype(np.float32),
    people=np.array(people), kinds=np.array(kinds),
    eeg_tokens=np.stack([[server.REAL_AVG[p][k]["soft"].cpu().numpy() for k in kinds] for p in people]).astype(np.float32),
    eeg_reads=cell("reads"), eeg_position=cell("position").astype(np.float32))
d = np.load("mindbridge_tokens.npz")
print({k: d[k].shape for k in d.files})
