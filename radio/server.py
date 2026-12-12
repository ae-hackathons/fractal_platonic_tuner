"""State radio: tune between emotional states and chat with Qwen3-0.6B.

Each station is a short phrase (" User is calm confident"). The dial position is turned
into four "soft tokens" (a blend of the two nearest stations' word vectors) and placed in
the system prompt where the brain translator's output would go.

A second band plays real EEG from PhysioNet EEGMAT: the rest and mental-arithmetic
recordings of 10 people the translator never trained on (see pipeline/eegmat_bridge.py), plus the
same arithmetic recording through a scrambled-label translator as a control.
It needs pipeline/registers_eegmat.npz from pipeline/extract_eegmat.py.

Run:  .venv/bin/python radio/server.py     then open http://127.0.0.1:4911
"""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

PORT = int(os.environ.get("PORT", "4911"))
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HERE = Path(__file__).parent

# Order along the dial. Blends are only possible between neighbours.
STATIONS = [
    ("Calm and confident", "calm", "confident"),
    ("Curious and excited", "curious", "excited"),
    ("Focused and determined", "focused", "determined"),
    ("Bored and distracted", "bored", "distracted"),
    ("Tired and sleepy", "tired", "sleepy"),
    ("Sad and lonely", "sad", "lonely"),
    ("Anxious and worried", "anxious", "worried"),
    ("Overwhelmed and confused", "overwhelmed", "confused"),
    ("Frustrated and angry", "frustrated", "angry"),
]

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to(DEVICE).eval()
embed = llm.get_input_embeddings()
VOCAB = embed.weight.detach().float()
VOCAB_UNIT = torch.nn.functional.normalize(VOCAB, dim=-1)
NORM = VOCAB.norm(dim=-1).mean().item()

def _anchor(a, b):
    ids = tok.encode(f" User is {a} {b}", add_special_tokens=False)
    assert len(ids) == 4, (a, b, ids)
    return VOCAB[ids]

ANCHORS = torch.stack([_anchor(a, b) for _, a, b in STATIONS])  # (stations, 4, 1024)

def soft_tokens(position: float) -> torch.Tensor:
    position = min(max(float(position), 0.0), len(STATIONS) - 1.0)
    i = min(int(position), len(STATIONS) - 2)
    t = position - i
    s = (1 - t) * ANCHORS[i] + t * ANCHORS[i + 1]
    return s * (NORM / (s.norm(dim=-1, keepdim=True) + 1e-8))  # keep each token at a normal word's length

def reads_as(s: torch.Tensor) -> str:
    """The real words closest to the two state tokens: what the model effectively hears."""
    ids = (torch.nn.functional.normalize(s[2:], dim=-1) @ VOCAB_UNIT.T).argmax(-1).tolist()
    return " ".join(tok.decode([i]).strip() for i in ids)

# ---------- real band: EEG from 10 people the translator never trained on ----------
sys.path.insert(0, str(HERE.parent / "pipeline"))
import eegmat_bridge as bridge

REAL = {}  # person -> {"rest" | "arithmetic" | "shuffled": [ {soft, reads, position} per 8 s window ]}
REAL_AVG = {}  # same keys, one entry: the translator's output averaged over the whole recording
_reg = HERE.parent / "pipeline" / "registers_eegmat.npz"
if _reg.exists():
    # The two phrases the translator is trained toward name the tasks, not a feeling.
    EEG_ANCHORS = torch.stack([_anchor(*bridge.REST), _anchor(*bridge.ARITHMETIC)])
    calm, over = EEG_ANCHORS[0].cpu().numpy(), EEG_ANCHORS[1].cpu().numpy()
    out = bridge.fit(calm, over, _reg)

    def _trials(pred):
        s = torch.tensor(pred, dtype=torch.float32, device=DEVICE)
        s = s * (NORM / (s.norm(dim=-1, keepdim=True) + 1e-8))  # L2 norm-matching, token by token
        pos = bridge.position(s.cpu().numpy(), calm, over)
        return [dict(soft=s[k], reads=reads_as(s[k]), position=float(pos[k])) for k in range(len(s))]

    for person in bridge.TEST_PEOPLE:
        rest = (out["subject"] == person) & (out["task"] == "rest")
        arith = (out["subject"] == person) & (out["task"] == "arithmetic")
        REAL[person] = {"rest": _trials(out["real"][rest]), "arithmetic": _trials(out["real"][arith]),
                        "shuffled": _trials(out["shuffled"][arith])}  # same arithmetic EEG, scrambled translator
        REAL_AVG[person] = {"rest": _trials(out["real"][rest].mean(0, keepdims=True))[0],
                            "arithmetic": _trials(out["real"][arith].mean(0, keepdims=True))[0],
                            "shuffled": _trials(out["shuffled"][arith].mean(0, keepdims=True))[0]}

def real_trial(data):
    trials = REAL[int(data.get("person", bridge.TEST_PEOPLE[0]))][data.get("kind", "rest")]
    return trials[int(data.get("index", 0)) % len(trials)], trials

def tokens_for(data) -> torch.Tensor:
    if data.get("band") == "real":
        return real_trial(data)[0]["soft"]
    return soft_tokens(data.get("position", 0))

SLOT = "<|BRAIN_SLOT|>"
def system_prompt(signal: bool, instructions: bool) -> str:
    if not signal:
        return "You are a helpful assistant."
    if instructions:
        return (f"You are a helpful assistant talking with a user. Current user neural state:{SLOT}. "
                "Adapt your tone, pace and level of detail to that state.")
    return f"Current user neural state:{SLOT}."

def build_inputs(messages, soft, signal, instructions):
    chat = [{"role": "system", "content": system_prompt(signal, instructions)}]
    chat += [{"role": m["role"], "content": str(m["content"]).replace(SLOT, "")} for m in messages
             if m.get("role") in ("user", "assistant")]
    text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = lambda t: tok.encode(t, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    if not signal:
        return embed(ids(text))
    pre, suf = text.split(SLOT)
    return torch.cat([embed(ids(pre)), soft.unsqueeze(0).to(torch.bfloat16), embed(ids(suf))], dim=1)

class _Stop(StoppingCriteria):
    def __init__(self, event): self.event = event
    def __call__(self, input_ids, scores, **kw): return self.event.is_set()

BUSY = threading.Lock()

def stream_reply(messages, soft, signal, instructions):
    """Yields ("think" | "answer", text piece). Same random seed every time, so two
    replies to the same conversation differ only because the dial or switches moved."""
    stop = threading.Event()
    streamer = TextIteratorStreamer(tok, skip_special_tokens=True)
    with torch.no_grad():
        x = build_inputs(messages, soft, signal, instructions)

    def run():
        torch.manual_seed(42)
        with torch.no_grad():
            llm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=DEVICE),
                         max_new_tokens=1200, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                         pad_token_id=tok.eos_token_id, streamer=streamer,
                         stopping_criteria=StoppingCriteriaList([_Stop(stop)]))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    full, sent = "", {"think": 0, "answer": 0}
    try:
        for piece in streamer:
            full += piece
            think, closed, answer = full.partition("</think>")
            parts = {"think": think.replace("<think>", "").lstrip("\n"), "answer": answer.lstrip("\n") if closed else ""}
            if not closed:  # hold back a possibly half-printed closing tag
                cut = parts["think"].rfind("<")
                if cut != -1 and "</think>".startswith(parts["think"][cut:]):
                    parts["think"] = parts["think"][:cut]
            for kind in ("think", "answer"):
                if len(parts[kind]) > sent[kind]:
                    yield kind, parts[kind][sent[kind]:]
                    sent[kind] = len(parts[kind])
    finally:
        stop.set()
        worker.join()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/stations":
            self._json({"named": [{"name": n, "short": a} for n, a, _ in STATIONS], "real_people": sorted(REAL)})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        except ValueError:
            return self._json({"error": "bad request"}, 400)
        if self.path == "/api/read":
            if data.get("band") != "real":
                return self._json({"reads": reads_as(soft_tokens(data.get("position", 0)))})
            trial, trials = real_trial(data)
            return self._json({"reads": trial["reads"], "position": trial["position"],
                               "index": int(data.get("index", 0)) % len(trials), "of": len(trials),
                               "same": sum(t["reads"] == trial["reads"] for t in trials)})
        if self.path != "/api/chat":
            return self._json({"error": "not found"}, 404)
        if not BUSY.acquire(timeout=15):  # a reply that was just stopped needs a moment to wind down
            return self._json({"error": "The model is still writing another reply."}, 409)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()  # HTTP/1.0: the body ends when the connection closes
            gen = stream_reply(data.get("messages", []), tokens_for(data),
                               bool(data.get("signal", True)), bool(data.get("instructions", True)))
            try:
                for kind, piece in gen:
                    self.wfile.write((json.dumps({"type": kind, "text": piece}) + "\n").encode())
                    self.wfile.flush()
                self.wfile.write(b'{"type": "done"}\n')
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page pressed Stop or went away
            finally:
                gen.close()
        finally:
            BUSY.release()

def serve(port=PORT):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)

if __name__ == "__main__":
    server = serve()
    print(f"State radio is on: http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()
