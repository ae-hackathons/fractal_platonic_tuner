"""Real EEG (OpenNeuro ds007262, 7 arithmetic difficulty levels) -> brain-model registers.

One 8 s window per real (non-tutorial) question: the 2 s before the 6 s answer period
plus the answer period itself. Saves registers.npz.
Run: .venv/bin/python extract_real.py
"""
import csv, glob, os
import mne, numpy as np, torch
from universal_brain import load_encoder, load_processor

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LEVELS = ["0.6-1.5", "1.5-2.4", "2.4-3.3", "3.3-4.2", "4.2-5.1", "5.1-6.0", "6.0-6.9"]
EEG = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
RENAME = {"FP1": "Fp1", "FP2": "Fp2", "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}  # old 10-20 names

processor = load_processor("base", device="eeg")
encoder = load_encoder("base", device="eeg", progress=False).to(DEVICE).eval()
encoder.representation = "registers"

X, subj, level, correct = [], [], [], []
for vhdr in sorted(glob.glob("data/ds007262/sub-*/eeg/*_eeg.vhdr")):
    sid = os.path.basename(vhdr).split("_")[0]
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
    raw.rename_channels(RENAME).pick(EEG).set_montage("standard_1020")
    rows = list(csv.DictReader(open(vhdr.replace("_eeg.vhdr", "_events.tsv")), delimiter="\t"))
    trials = [r for r in rows if r["trial_type"] in LEVELS and r["istutorial"].lower() == "false"]
    starts = [float(r["onset"]) - 2.0 for r in trials]
    assert starts[-1] + 8.0 <= raw.times[-1], sid
    with torch.no_grad():
        regs = encoder(**processor(raw, starts=starts, duration=8.0)).float().cpu().numpy()
    assert regs.shape == (len(trials), 4, 768) and np.isfinite(regs).all(), (sid, regs.shape)
    X.append(regs); subj += [sid] * len(trials)
    level += [LEVELS.index(r["trial_type"]) + 1 for r in trials]
    correct += [int(r["response_accuracy"]) for r in trials]
    print(sid, len(trials), "trials", f"{raw.times[-1]:.0f}s", flush=True)

np.savez("registers.npz", X=np.concatenate(X), subject=np.array(subj), level=np.array(level), correct=np.array(correct))
print("saved", np.concatenate(X).shape)
