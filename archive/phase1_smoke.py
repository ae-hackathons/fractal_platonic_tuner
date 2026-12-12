"""Phase 1 synthetic smoke test: EEG registers -> Ridge -> Qwen3 soft tokens.

Run: .venv/bin/python phase1_smoke.py
"""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import time
import numpy as np
import mne
import torch
from sklearn.linear_model import Ridge
from transformers import AutoModelForCausalLM, AutoTokenizer
from universal_brain import load_encoder, load_processor

# ---------------------------------------------------------
# 1. Device & Precision Setup (Apple Silicon Metal)
# ---------------------------------------------------------
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LLM_DTYPE = torch.bfloat16
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42").split(",")]
print(f"Running on: {DEVICE} | LLM dtype: {LLM_DTYPE} | seeds: {SEEDS}")

# ---------------------------------------------------------
# 2. Synthetic EEG Generator (200Hz, standard 10-20)
#    Swap this with real BIDS/MNE data in Phase 2
# ---------------------------------------------------------
# The encoder's preprocessing high-passes at 0.1 Hz (a 33 s FIR) and rejects shorter
# recordings, so we synthesise 40 s and encode one 8 s window from the middle.
RECORDING_S, WINDOW_START_S, WINDOW_S = 40.0, 16.0, 8.0

def make_synthetic_eeg(state: str, n_samples: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    sfreq = 200.0
    duration = RECORDING_S
    n_times = int(sfreq * duration)
    t = np.arange(n_times) / sfreq

    ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz"]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage("standard_1020")

    raws = []
    for _ in range(n_samples):
        noise = rng.normal(0, 1e-6, size=(len(ch_names), n_times))
        phase = rng.uniform(0, 2 * np.pi, size=(len(ch_names), 1))
        if state == "calm":
            sig = 15e-6 * np.sin(2 * np.pi * 10.0 * t + phase)
        elif state == "overloaded":
            sig = (
                12e-6 * np.sin(2 * np.pi * 6.0 * t + phase)
                + 10e-6 * np.sin(2 * np.pi * 24.0 * t + phase * 1.3)
            )
        else:  # 50/50 blend (unseen test condition)
            sig = (
                7.5e-6 * np.sin(2 * np.pi * 10.0 * t + phase)
                + 6e-6 * np.sin(2 * np.pi * 6.0 * t + phase)
                + 5e-6 * np.sin(2 * np.pi * 24.0 * t + phase * 1.3)
            )
        raws.append(mne.io.RawArray(sig + noise, info, verbose=False))
    return raws

# ---------------------------------------------------------
# 3. Extract 4 Register Tokens from universal-brain-base
# ---------------------------------------------------------
print("\n[1/4] Loading facebook/universal-brain-base (EEG registers)...")
processor = load_processor("base", device="eeg")
# universal-brain 0.1.1 has no `representation=` argument on load_encoder; the
# wrapped encoder reads this attribute on each forward pass.
brain_encoder = load_encoder("base", device="eeg", progress=False).to(DEVICE).eval()
brain_encoder.representation = "registers"

@torch.no_grad()
def extract_registers(raw_list):
    all_regs = []
    for raw in raw_list:
        inputs = processor(raw, starts=[WINDOW_START_S], duration=WINDOW_S)  # stays on CPU; encoder moves it
        regs = brain_encoder(**inputs)
        all_regs.append(regs.squeeze(0).float().cpu().numpy())
    return np.stack(all_regs)  # (N, 4, 768)

t0 = time.time()
X_calm = extract_registers(make_synthetic_eeg("calm", n_samples=12, seed=1))
X_over = extract_registers(make_synthetic_eeg("overloaded", n_samples=12, seed=2))
X_mid_test = extract_registers(make_synthetic_eeg("mixed", n_samples=1, seed=99))[0]
X_calm_test = extract_registers(make_synthetic_eeg("calm", n_samples=1, seed=100))[0]
X_over_test = extract_registers(make_synthetic_eeg("overloaded", n_samples=1, seed=101))[0]
print(f"Extracted registers shape: {X_calm.shape} in {time.time() - t0:.1f}s")
assert X_calm.shape[1:] == (4, 768), X_calm.shape
assert np.isfinite(X_calm).all() and np.isfinite(X_over).all()

# How separable are the two classes in register space, relative to within-class spread?
_c, _o = X_calm.reshape(12, -1), X_over.reshape(12, -1)
between = np.linalg.norm(_c.mean(0) - _o.mean(0))
within = 0.5 * (np.linalg.norm(_c - _c.mean(0), axis=1).mean() + np.linalg.norm(_o - _o.mean(0), axis=1).mean())
print(f"Register separation: between-class {between:.3f} vs within-class {within:.3f} (ratio {between / within:.2f})")

# ---------------------------------------------------------
# 4. Load Qwen3-0.6B & Build 4-Token Semantic Anchors
# ---------------------------------------------------------
print("\n[2/4] Loading Qwen/Qwen3-0.6B...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=LLM_DTYPE).to(DEVICE).eval()

embed_layer = llm.get_input_embeddings()
VOCAB = embed_layer.weight.detach().float()
TARGET_NORM = VOCAB.norm(dim=-1).mean().item()
print(f"Qwen3 embed dim: {embed_layer.embedding_dim} | Avg token L2 norm: {TARGET_NORM:.4f}")

def get_4token_anchor(text: str):
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert len(ids) == 4, f"Anchor '{text}' is {len(ids)} tokens, need exactly 4: {[tokenizer.decode([i]) for i in ids]}"
    print(f"  Anchor '{text}' -> tokens: {[tokenizer.decode([i]) for i in ids]}")
    with torch.no_grad():
        emb = embed_layer(torch.tensor(ids, device=DEVICE)).float().cpu().numpy()
    return emb  # (4, 1024)

Y_calm_anchor = get_4token_anchor(" User is calm confident")
Y_over_anchor = get_4token_anchor(" User is overwhelmed confused")

# ---------------------------------------------------------
# 5. Fit Ridge Regression (+ Shuffled Control)
# ---------------------------------------------------------
print("\n[3/4] Fitting Ridge Regression (Real vs. Shuffled Control)...")
X_train = np.concatenate([X_calm, X_over], axis=0).reshape(24, -1)
Y_train = np.concatenate(
    [np.repeat(Y_calm_anchor[None], 12, axis=0), np.repeat(Y_over_anchor[None], 12, axis=0)],
    axis=0,
).reshape(24, -1)

ridge_real = Ridge(alpha=10.0).fit(X_train, Y_train)
perm = np.random.default_rng(42).permutation(len(Y_train))
ridge_shuffled = Ridge(alpha=10.0).fit(X_train, Y_train[perm])

def project_to_soft_tokens(reg_4x768: np.ndarray, model: Ridge) -> torch.Tensor:
    pred = model.predict(reg_4x768.reshape(1, -1)).reshape(4, -1)
    t = torch.tensor(pred, dtype=torch.float32, device=DEVICE)
    t = t * (TARGET_NORM / (t.norm(dim=-1, keepdim=True) + 1e-8))  # norm-match to vocab
    return t.unsqueeze(0).to(LLM_DTYPE)  # (1, 4, 1024)

def describe(soft: torch.Tensor) -> str:
    """Nearest vocab token per slot, plus where slots 3-4 (the only ones that differ
    between anchors) sit between the calm (0) and overloaded (1) anchors."""
    s = soft[0].float()
    sims = torch.nn.functional.normalize(s, dim=-1) @ torch.nn.functional.normalize(VOCAB, dim=-1).T
    nearest = [tokenizer.decode([i]) for i in sims.argmax(-1).tolist()]
    a = torch.tensor(Y_calm_anchor[2:], device=DEVICE).flatten()
    b = torch.tensor(Y_over_anchor[2:], device=DEVICE).flatten()
    pos = (torch.dot(s[2:].flatten() - a, b - a) / torch.dot(b - a, b - a)).item()
    return f"nearest tokens {nearest} | position calm(0)..overloaded(1): {pos:+.2f}"

# ---------------------------------------------------------
# 6. Splice Soft Tokens into Qwen3 Prompt & Generate
# ---------------------------------------------------------
PLACEHOLDER = "<|BRAIN_SLOT|>"
SYSTEM_PROMPT = (
    "You are an adaptive tutor. Current user neural state:"
    f"{PLACEHOLDER}. "
    "If the user is overwhelmed or confused, simplify drastically, use a gentle analogy, and go step by step. "
    "If the user is calm and confident, be concise and technical."
)
USER_PROMPT = "Explain how backpropagation works."

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": USER_PROMPT},
]
full_text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
prefix_text, suffix_text = full_text.split(PLACEHOLDER)
prefix_ids = tokenizer.encode(prefix_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
suffix_ids = tokenizer.encode(suffix_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)

ADAPT_PHRASES = ["simpl", "analog", "step by step", "step-by-step", "overwhelm", "confus", "gentle", "imagine", "like a"]

@torch.no_grad()
def run_condition(name: str, soft_tokens: torch.Tensor):
    inputs_embeds = torch.cat([embed_layer(prefix_ids), soft_tokens, embed_layer(suffix_ids)], dim=1)
    attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=DEVICE)
    print(f"\n{'=' * 60}\nCONDITION: {name}\nSoft tokens: {describe(soft_tokens)}")
    for seed in SEEDS:
        torch.manual_seed(seed)
        out_ids = llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=int(os.environ.get("MAX_NEW_TOKENS", "600")),
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            pad_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(out_ids[0], skip_special_tokens=False)
        closed = "</think>" in text
        think = text.split("</think>")[0].replace("<think>", "").strip()
        answer = text.split("</think>")[-1].replace("<|im_end|>", "").strip() if closed else ""
        hits = {p: (think + answer).lower().count(p) for p in ADAPT_PHRASES}
        print(f"\n[seed {seed}] think words: {len(think.split())} | answer words: {len(answer.split())} "
              f"| think closed: {closed} | adaptation hits: {sum(hits.values())} { {k: v for k, v in hits.items() if v} }")
        print(f"--- <think> ---\n{think[:500]}")
        print(f"--- answer ---\n{answer[:500]}")

print("\n[4/4] Running Qwen3-0.6B across 4 neural conditions...")
run_condition("1. CALM EEG (Real Ridge)", project_to_soft_tokens(X_calm_test, ridge_real))
run_condition("2. OVERLOADED EEG (Real Ridge)", project_to_soft_tokens(X_over_test, ridge_real))
run_condition("3. 50/50 INTERPOLATED EEG (Unseen)", project_to_soft_tokens(X_mid_test, ridge_real))
run_condition("4. OVERLOADED EEG (Shuffled Control)", project_to_soft_tokens(X_over_test, ridge_shuffled))
