"""Fractal Platonic Tuner: tune a user state and chat with Qwen3-0.6B, which receives that state as
four soft tokens spliced into its system prompt.

Two sources for the state:
  Typed phrases    nine phrases we wrote (the word vectors of a phrase like " User is calm confident"), no brain data
  Real EEG band    10 people from PhysioNet EEGMAT that the translator never trained on. Their
                   rest and mental-arithmetic recordings, plus the same arithmetic recording
                   through a translator trained on scrambled labels (control).

All soft tokens are precomputed in mindbridge_tokens.npz (see pipeline/export_tokens.py), so this app
needs neither the brain model nor the EEG recordings.

Run:  streamlit run streamlit_app.py
"""
import os, threading, time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
MODEL = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "1200"))
SLOT = "<|BRAIN_SLOT|>"
KIND_LABELS = {"rest": "Rest", "arithmetic": "Arithmetic", "shuffled": "Shuffled control"}
STARTERS = ["Explain how backpropagation works.", "I have an exam tomorrow and I haven't started.", "Teach me how to cook rice."]

st.set_page_config(page_title="Fractal Platonic Tuner", layout="wide")

# Glass edges for the controls, the same recipe as the explainer in docs/. Values adapted from Solid Glass
# (github.com/deeplethe/solid-glass, MIT), which is a React kit and cannot be loaded into Streamlit directly.
st.html("""<style>
:root { --rim: oklch(1 0 0 / 16%); --inner: oklch(1 0 0 / 4%); --edge: oklch(1 0 0 / 6%); --shade: oklch(0 0 0 / 60%); --contact: oklch(0 0 0 / 10%);
  --pane: inset 0 1px 0 var(--rim), inset 0 0 0 1px var(--inner), 0 0 0 1px var(--edge), 0 1px 2px var(--contact), 0 12px 32px -14px var(--shade);
  --control: inset 0 1px 0 oklch(1 0 0 / 11%), 0 0 0 1px var(--edge), 0 1px 2px var(--contact); }
.stButton button, [data-testid="stExpander"] details, [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: oklch(1 0 0 / 7%); border-color: transparent; box-shadow: var(--control); }
.stButton button:hover:not(:disabled) { background: oklch(1 0 0 / 11%); border-color: transparent; color: inherit; }
.stButton button:active:not(:disabled) { background: oklch(1 0 0 / 5%); transform: translateY(1px); color: inherit; }
.stButton button:disabled { background: oklch(1 0 0 / 3%); box-shadow: 0 0 0 1px var(--edge); }
.stButton button:focus-visible { outline: 2px solid oklch(1 0 0 / 40%); outline-offset: 2px; }
[data-testid="stChatInput"] > div, [data-testid="stChatMessage"] { background: oklch(1 0 0 / 4.5%); border-color: transparent; box-shadow: var(--pane); }
[data-testid="stChatMessage"] { padding: 16px; }
/* the two switches read as tabs: a dark track, and the chosen one is a brighter raised pane */
[data-testid="stButtonGroup"] [role="radiogroup"] { display: inline-flex; gap: 4px; padding: 4px; background: oklch(0 0 0 / 45%); border-radius: 14px;
  box-shadow: inset 0 1px 0 oklch(0 0 0 / 50%), inset 0 0 0 1px oklch(1 0 0 / 9%); }
button[data-variant="segmented_control"] { min-height: 36px; padding: 0 14px; border: 0 !important; border-radius: 10px !important; background: transparent !important; color: oklch(0.72 0 0) !important; }
button[data-variant="segmented_control"]:hover { background: oklch(1 0 0 / 7%) !important; color: oklch(0.985 0 0) !important; }
button[data-variant="segmented_control"][aria-checked="true"] { background: oklch(1 0 0 / 20%) !important; color: oklch(0.985 0 0) !important;
  box-shadow: inset 0 1px 0 oklch(1 0 0 / 32%), 0 0 0 1px oklch(1 0 0 / 12%), 0 2px 6px oklch(0 0 0 / 45%); }
button[data-variant="segmented_control"][aria-checked="true"] p { font-weight: 600; }
button[data-variant="segmented_control"]:focus-visible { outline: 2px solid oklch(1 0 0 / 40%); outline-offset: 2px; }
</style>""")


def cpu_budget():
    """Cores this container may really use. Hosts often show every core of the machine while
    limiting the container to a few, and torch then starts far too many threads and crawls."""
    cores = os.cpu_count() or 1
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            cores = min(cores, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return int(os.environ.get("TORCH_THREADS", min(cores, 8)))


@st.cache_resource(show_spinner="Loading Qwen3-0.6B, this takes a moment the first time")
def load_model():
    if torch.cuda.is_available():
        device, dtype = torch.device("cuda"), torch.bfloat16
    elif torch.backends.mps.is_available():
        device, dtype = torch.device("mps"), torch.bfloat16
    else:
        device, dtype = torch.device("cpu"), torch.float32  # half precision is slow or unsupported on most CPUs
        torch.set_num_threads(cpu_budget())
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    print(f"Fractal Platonic Tuner: device {device}, {dtype}, cpu_count {os.cpu_count()}, torch threads {torch.get_num_threads()}", flush=True)
    return tok, llm, device, threading.Lock()  # the lock: one reply at a time across all visitors


@st.cache_resource
def load_tokens():
    d = np.load(Path(__file__).parent / "mindbridge_tokens.npz")
    return {k: d[k] for k in d.files}


def system_prompt(signal, instructions):
    if not signal:
        return "You are a helpful assistant."
    if instructions:
        return (f"You are a helpful assistant talking with a user. Current user neural state:{SLOT}. "
                "Adapt your tone, pace and level of detail to that state.")
    return f"Current user neural state:{SLOT}."


def build_inputs(messages, soft, signal, instructions):
    tok, llm, device, _ = load_model()
    embed = llm.get_input_embeddings()
    chat = [{"role": "system", "content": system_prompt(signal, instructions)}]
    chat += [{"role": m["role"], "content": m["content"].replace(SLOT, "")} for m in messages]
    text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = lambda t: tok.encode(t, return_tensors="pt", add_special_tokens=False).to(device)
    if not signal:
        return embed(ids(text))
    pre, suf = text.split(SLOT)
    soft = torch.tensor(soft, device=device).to(embed.weight.dtype).unsqueeze(0)
    return torch.cat([embed(ids(pre)), soft, embed(ids(suf))], dim=1)


class _Stop(StoppingCriteria):
    def __init__(self, event): self.event = event
    def __call__(self, input_ids, scores, **kw): return self.event.is_set()


def stream_reply(messages, soft, signal, instructions):
    """Yields (reasoning so far, answer so far). The random seed is fixed, so two replies to
    the same conversation differ only because the state or the switches changed."""
    tok, llm, device, lock = load_model()
    stop = threading.Event()
    streamer = TextIteratorStreamer(tok, skip_special_tokens=True)
    with torch.no_grad():
        x = build_inputs(messages, soft, signal, instructions)

    def run():
        with lock, torch.no_grad():
            torch.manual_seed(42)
            llm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=device),
                         max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                         pad_token_id=tok.eos_token_id, streamer=streamer,
                         stopping_criteria=StoppingCriteriaList([_Stop(stop)]))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    full, started = "", time.time()
    try:
        for piece in streamer:
            full += piece
            think, closed, answer = full.partition("</think>")
            think = think.replace("<think>", "").strip()
            if not closed:  # hold back a half-printed closing tag
                cut = think.rfind("<")
                if cut != -1 and "</think>".startswith(think[cut:]):
                    think = think[:cut]
            yield think, answer.strip()
    finally:  # also reached when the visitor stops or reruns the page mid-reply
        stop.set()
        worker.join()
        n = len(tok.encode(full, add_special_tokens=False))
        print(f"Fractal Platonic Tuner: reply of {n} tokens in {time.time() - started:.0f} s", flush=True)


def show_reply(reply):
    st.caption(reply["setting"])
    with st.expander("Reasoning"):
        st.markdown(reply["think"] or "The model wrote no reasoning.")
    st.markdown(reply["answer"] or "The model did not finish an answer.")


# ---------------- page ----------------
T = load_tokens()
load_model()
turns = st.session_state.setdefault("turns", [])  # each: {"user": str, "replies": [{"setting", "think", "answer"}]}

def ask(text):
    turns.append({"user": text, "replies": []})
    st.session_state.pending = True

def ask_again():
    st.session_state.pending = True

def clear():
    turns.clear()
    st.session_state.pending = False

st.title("Fractal Platonic Tuner")
st.write("Chat with a small language model that is handed a signal alongside your message. "
         "Play the signal from a real brain recording, or pick a phrase we typed, and compare the replies.")

controls, chat = st.columns([4, 7], gap="large")

with controls:
    source = st.segmented_control("Where the signal comes from", ["Real EEG", "Typed phrases"], default="Real EEG",
                                  key="source") or "Real EEG"
    if source == "Typed phrases":
        names = [str(n) for n in T["preset_names"]]
        name = st.select_slider("Phrase", names, value=names[0], key="preset")
        soft = T["preset_tokens"][names.index(name)]
        label = f"Typed phrase, {name.lower()}"
        st.caption("These nine phrases are ones we typed. No brain data is involved. The model receives the word vectors of the phrase in its system prompt and never sees the words as text.")
    else:
        people = [int(p) for p in T["people"]]
        kinds = [str(k) for k in T["kinds"]]
        person = st.selectbox("Person", people, format_func=lambda p: f"Subject {p}", key="person")
        kind = st.segmented_control("Recording", kinds, format_func=KIND_LABELS.get, default="rest", key="kind") or "rest"
        i, j = people.index(person), kinds.index(kind)
        soft, reads, pos = T["eeg_tokens"][i, j], str(T["eeg_reads"][i, j]), float(T["eeg_position"][i, j])
        label = f"Real EEG, subject {person}, {KIND_LABELS[kind].lower()}, reads as {reads}"
        st.markdown(f"To the model this recording reads as **{reads}**.")
        st.progress(min(max(pos, 0.0), 1.0), text=f"{pos:.2f} on the line from \"resting quietly\" (0) to \"calculating mentally\" (1)")
        st.caption({
            "rest": "This person sitting at rest. The translator was trained on 26 other people to turn rest into \"resting quietly\".",
            "arithmetic": "This person doing mental subtraction. The translator was trained on 26 other people to turn it into \"calculating mentally\".",
            "shuffled": "The same arithmetic recording through a translator trained on scrambled labels. If replies here look "
                        "like the Arithmetic ones, the brain signal is not what is driving them.",
        }[kind] + " Each recording is averaged over its whole length.")

    signal = st.checkbox("Send the signal to the model", value=True, key="signal")
    instructions = st.checkbox("Tell the model to adapt to it", value=True, key="instructions", disabled=not signal)
    if not signal:
        setting = "No state sent"
    else:
        setting = label + (", told to adapt" if instructions else ", state only")

    st.button("Ask again at the current setting", on_click=ask_again, disabled=not turns or st.session_state.get("pending", False),
              help="Repeats your last message with the state and switches as they are now, and shows the replies side by side.",
              use_container_width=True)
    st.button("Clear the conversation", on_click=clear, disabled=not turns, use_container_width=True)
    st.caption("Qwen3-0.6B, frozen. EEG from PhysioNet EEGMAT (Zyma et al., 2019). Brain model facebook/universal-brain-base, "
               "non-commercial licence. A research demo, not a reading of anyone's real feelings.")

if prompt := st.chat_input("Ask something"):
    ask(prompt)

with chat:
    if not turns:
        st.write("Start with one of these, or type your own below.")
        for s in STARTERS:
            st.button(s, on_click=ask, args=(s,), key="starter " + s)
    pending = st.session_state.get("pending", False)
    for n, turn in enumerate(turns):
        live = pending and n == len(turns) - 1
        with st.chat_message("user"):
            st.markdown(turn["user"])
        with st.chat_message("assistant"):
            count = len(turn["replies"]) + live
            cols = st.columns(min(count, 3)) if count > 1 else [st.container()]
            for k, reply in enumerate(turn["replies"]):
                with cols[k % len(cols)]:
                    show_reply(reply)
            if live:
                history = [m for t in turns[:n] if t["replies"]
                           for m in ({"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["replies"][-1]["answer"]})]
                history.append({"role": "user", "content": turn["user"]})
                with cols[len(turn["replies"]) % len(cols)]:
                    st.caption(setting)
                    with st.expander("Reasoning", expanded=True):
                        think_box = st.empty()
                    answer_box = st.empty()
                    think = answer = ""
                    think_box.markdown("Thinking")
                    for think, answer in stream_reply(history, soft, signal, signal and instructions):
                        think_box.markdown(think or "Thinking")
                        answer_box.markdown(answer)
                turn["replies"].append({"setting": setting, "think": think, "answer": answer})
                st.session_state.pending = False
                st.rerun()
