"""PhysioNet EEGMAT v1.0.0 -> brain-model registers.

36 people, 19-channel 10-20 EEG. SubjectNN_1.edf is rest (about 3 minutes),
SubjectNN_2.edf is mental arithmetic (about 1 minute). Every recording is cut into
back-to-back 8 s windows and each window becomes 4 register tokens of 768 numbers.
Saves pipeline/registers_eegmat.npz.   Run from the repo root: .venv/bin/python pipeline/extract_eegmat.py
"""
import glob, os
import mne, numpy as np, torch
from universal_brain import load_encoder, load_processor

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
EEG = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "T7", "T8", "C3", "C4", "P7", "P8", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz"]
OLD = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}  # older 10-20 names for the same sites
WINDOW = 8.0

processor = load_processor("base", device="eeg")
encoder = load_encoder("base", device="eeg", progress=False).to(DEVICE).eval()
encoder.representation = "registers"  # universal-brain 0.1.1 takes no representation= argument

X, subject, task, start = [], [], [], []
for path in sorted(glob.glob("data/eegmat/Subject*_*.edf")):
    name = os.path.basename(path)[:-4]
    sid, kind = int(name[7:9]), {"1": "rest", "2": "arithmetic"}[name[-1]]
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    raw.rename_channels(lambda c: OLD.get(c.replace("EEG ", ""), c.replace("EEG ", "")))
    raw.pick(EEG).set_montage("standard_1020")  # drops the ear reference and ECG channels
    starts = list(np.arange(0.0, raw.times[-1] - WINDOW + 1e-6, WINDOW))
    with torch.no_grad():
        regs = encoder(**processor(raw, starts=starts, duration=WINDOW)).float().cpu().numpy()
    assert regs.shape == (len(starts), 4, 768) and np.isfinite(regs).all(), (name, regs.shape)
    X.append(regs); subject += [sid] * len(starts); task += [kind] * len(starts); start += starts
    print(name, kind, f"{raw.times[-1]:.0f}s", len(starts), "windows", flush=True)

np.savez("pipeline/registers_eegmat.npz", X=np.concatenate(X), subject=np.array(subject), task=np.array(task), start=np.array(start))
print("saved", np.concatenate(X).shape)
