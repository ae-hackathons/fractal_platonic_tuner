"""Real EEG end to end: translator trained on 14 people, tested on 4 it never saw.

For each held-out trial of the easiest (1), middle (4) and hardest (7) level, the
translated brain signal is placed in Qwen3's system prompt and Qwen3 answers the same
question. A scrambled-label translator on hardest-level trials is the control.
Run: .venv/bin/python llm_real.py
"""
import collections, json, os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import numpy as np, textstat, torch
from scipy.stats import mannwhitneyu
from sklearn.linear_model import Ridge
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
d = np.load("registers.npz")
X, subj, level = d["X"].reshape(len(d["X"]), -1), d["subject"], d["level"]
TEST = ["sub-016", "sub-018", "sub-019", "sub-020"]  # rule: the last four participant IDs
test = np.isin(subj, TEST)
train = ~test & np.isin(level, [1, 7])

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
tok.padding_side = "left"
llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to(DEVICE).eval()
emb = llm.get_input_embeddings()
VOCAB = emb.weight.detach().float()
NORM = VOCAB.norm(dim=-1).mean().item()

def anchor(text):
    ids = tok.encode(text, add_special_tokens=False)
    assert len(ids) == 4, ids
    return VOCAB[ids].cpu().numpy()

A_EASY, A_HARD = anchor(" User is calm confident"), anchor(" User is overwhelmed confused")
Y = np.where((level[train] == 7)[:, None], A_HARD.reshape(1, -1), A_EASY.reshape(1, -1))
real = Ridge(alpha=10.0).fit(X[train], Y)
shuffled = Ridge(alpha=10.0).fit(X[train], Y[np.random.default_rng(42).permutation(len(Y))])

def soft_tokens(model, rows):
    t = torch.tensor(model.predict(X[rows]).reshape(len(rows), 4, -1), dtype=torch.float32, device=DEVICE)
    return t * (NORM / (t.norm(dim=-1, keepdim=True) + 1e-8))

def describe(s):
    sims = torch.nn.functional.normalize(s, dim=-1) @ torch.nn.functional.normalize(VOCAB, dim=-1).T
    words = [" ".join(tok.decode([i]).strip() for i in row[2:]) for row in sims.argmax(-1).tolist()]
    a = torch.tensor(A_EASY[2:], device=DEVICE).flatten(); b = torch.tensor(A_HARD[2:], device=DEVICE).flatten()
    pos = ((s[:, 2:].flatten(1) - a) @ (b - a) / torch.dot(b - a, b - a)).cpu().numpy()
    return words, pos

SLOT = "<|BRAIN_SLOT|>"
def prompt_parts(system):
    text = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": "Explain how backpropagation works."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pre, suf = text.split(SLOT)
    return [emb(tok.encode(p, return_tensors="pt", add_special_tokens=False).to(DEVICE)) for p in (pre, suf)]

PROMPTS = {
    "with instructions": f"You are an adaptive tutor. Current user neural state:{SLOT}. "
        "If the user is overwhelmed or confused, simplify drastically, use a gentle analogy, and go step by step. "
        "If the user is calm and confident, be concise and technical.",
    "no instructions": f"Current user neural state:{SLOT}.",
}
ADAPT = ["simpl", "analog", "step by step", "step-by-step", "overwhelm", "confus", "gentle", "imagine", "like a"]

@torch.no_grad()
def generate(parts, s):
    n = len(s)
    x = torch.cat([parts[0].expand(n, -1, -1), s.to(torch.bfloat16), parts[1].expand(n, -1, -1)], dim=1)
    torch.manual_seed(42)
    out = llm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=DEVICE),
                       max_new_tokens=700, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                       pad_token_id=tok.eos_token_id)
    res = []
    for text in tok.batch_decode(out, skip_special_tokens=True):
        closed = "</think>" in text
        think = text.split("</think>")[0].replace("<think>", "").strip()
        answer = text.split("</think>")[-1].strip() if closed else ""
        res.append(dict(think=think, answer=answer, closed=closed,
                        grade=textstat.flesch_kincaid_grade(answer) if answer else float("nan"),
                        answer_words=len(answer.split()), think_words=len(think.split()),
                        adapt=sum((think + answer).lower().count(p) for p in ADAPT),
                        mentions_state=any(w in think.lower() for w in ("overwhelm", "confus", "calm", "confident", "neural state"))))
    return res

conds = [("Easiest questions (level 1)", real, np.where(test & (level == 1))[0]),
         ("Middle questions (level 4)", real, np.where(test & (level == 4))[0]),
         ("Hardest questions (level 7)", real, np.where(test & (level == 7))[0]),
         ("Hardest, scrambled translator", shuffled, np.where(test & (level == 7))[0])]
results = {}
for pname, system in PROMPTS.items():
    parts = prompt_parts(system)
    print(f"\n######## System prompt: {pname}")
    for cname, model, rows in conds:
        s = soft_tokens(model, rows)
        words, pos = describe(s)
        r = generate(parts, s)
        results[f"{pname} | {cname}"] = dict(words=words, pos=pos.tolist(), runs=r)
        g = np.array([x["grade"] for x in r])
        print(f"\n{cname}: {len(rows)} trials")
        print(f"  translator output position (0 easy .. 1 hard): mean {pos.mean():.2f}, range {pos.min():.2f} to {pos.max():.2f}")
        print(f"  read by the language model as: {dict(collections.Counter(words).most_common(4))}")
        print(f"  answer reading grade {np.nanmean(g):.1f} +/- {np.nanstd(g):.1f} | answer words {np.mean([x['answer_words'] for x in r]):.0f} "
              f"| thinking words {np.mean([x['think_words'] for x in r]):.0f} | adaptation phrases {np.mean([x['adapt'] for x in r]):.1f} "
              f"| thinking mentions user state {sum(x['mentions_state'] for x in r)}/{len(r)} | finished {sum(x['closed'] for x in r)}/{len(r)}")
    for metric in ("grade", "adapt", "answer_words"):
        e = [x[metric] for x in results[f"{pname} | {conds[0][0]}"]["runs"] if x["closed"]]
        h = [x[metric] for x in results[f"{pname} | {conds[2][0]}"]["runs"] if x["closed"]]
        c = [x[metric] for x in results[f"{pname} | {conds[3][0]}"]["runs"] if x["closed"]]
        print(f"  {metric}: easiest vs hardest p={mannwhitneyu(e, h).pvalue:.3f} | hardest vs scrambled p={mannwhitneyu(h, c).pvalue:.3f}")
json.dump(results, open("llm_real_results.json", "w"), indent=1)
