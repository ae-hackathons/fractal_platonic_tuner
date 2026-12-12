"""Batch evaluation: does real EEG, through the translator, change what Qwen3 writes?

10 prompts x 10 unseen people (EEGMAT Subject26 to Subject35). For each person the middle
8 s window of each recording is used. Conditions:
  rest        real translator on the person's rest EEG
  arithmetic  real translator on the person's mental-arithmetic EEG
  shuffled    scrambled-label translator on the same arithmetic EEG (control)
  state_off   no state in the prompt at all (baseline, 10 random draws per prompt)
The three EEG conditions run twice: with the "adapt to that state" instruction and without.
Uses the same model, prompts and soft-token code as the radio (radio/server.py).

Run from the repo root (results go to results/):
      .venv/bin/python pipeline/eval_eeg.py            writes eval_eeg.csv and two plots
      .venv/bin/python pipeline/eval_eeg.py --plots-only   redraws the plots from the CSV
      .venv/bin/python pipeline/eval_eeg.py --average      averages each whole recording instead of using
                                                  its middle window; writes eval_eeg_avg.csv and *_avg.png
"""
import csv, os, sys
import numpy as np

AVERAGE = "--average" in sys.argv  # one state per recording: the translator's output averaged over all its windows
CSV, PLOTS = "results/eval_eeg.csv", ("results/eval_adaptation.png", "results/eval_reading_grade.png")
if AVERAGE:
    CSV, PLOTS = "results/eval_eeg_avg.csv", ("results/eval_adaptation_avg.png", "results/eval_reading_grade_avg.png")
PROMPTS = [
    "Explain how backpropagation works.",
    "I have an exam tomorrow and I haven't started.",
    "Can you help me plan my week?",
    "What is a derivative in calculus?",
    "How do I write a cover letter?",
    "Explain what inflation is.",
    "I need to fix a bug in my code but I don't know where to start.",
    "How does the immune system fight a virus?",
    "Teach me how to cook rice.",
    "What should I know before investing in stocks?",
]
# Fixed before any results were seen: wording that fits a reply to someone overwhelmed.
ADAPT = ["simpl", "step by step", "step-by-step", "overwhelm", "confus", "gentle", "imagine", "analog", "don't worry",
         "deep breath", "take a breath", "break it down", "one at a time", "one step", "no rush", "it's okay", "slow", "small"]
STATE_WORDS = ["overwhelm", "confus", "calm", "confident", "neural state"]
CONDITIONS = ["rest", "arithmetic", "shuffled"]
COLUMNS = ["prompt_id", "prompt", "subject", "condition", "instructions", "window", "position", "reads", "finished",
           "think_words", "answer_words", "reading_grade", "adaptation_phrases", "thinking_mentions_state", "answer", "thinking"]

def generate():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    sys.path.insert(0, "radio")
    import server, textstat, torch
    count = lambda text, words: sum(text.lower().replace("’", "'").count(w) for w in words)

    @torch.no_grad()
    def run(prompt_id, rows, signal, instructions):
        """rows: list of (subject, condition, window, trial or None). One batch, one seed per prompt."""
        msgs = [{"role": "user", "content": PROMPTS[prompt_id]}]
        dummy = server.soft_tokens(0)
        x = torch.cat([server.build_inputs(msgs, t["soft"] if t else dummy, signal, instructions) for *_, t in rows])
        torch.manual_seed(1000 + prompt_id)
        out = server.llm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=x.device),
                                  max_new_tokens=700, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                                  pad_token_id=server.tok.eos_token_id)
        for (subject, condition, window, t), text in zip(rows, server.tok.batch_decode(out, skip_special_tokens=True)):
            think, closed, answer = text.partition("</think>")
            think, answer = think.replace("<think>", "").strip(), answer.strip()
            yield dict(prompt_id=prompt_id, prompt=PROMPTS[prompt_id], subject=subject, condition=condition,
                       instructions="n/a" if not signal else "on" if instructions else "off", window=window,
                       position=f"{t['position']:.3f}" if t else "", reads=t["reads"] if t else "", finished=int(bool(closed and answer)),
                       think_words=len(think.split()), answer_words=len(answer.split()),
                       reading_grade=f"{textstat.flesch_kincaid_grade(answer):.2f}" if answer else "",
                       adaptation_phrases=count(answer, ADAPT), thinking_mentions_state=int(count(think, STATE_WORDS) > 0),
                       answer=answer, thinking=think)

    people = sorted(server.REAL)
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader()
        for pid in range(len(PROMPTS)):
            if AVERAGE:
                eeg = [(p, c, "average", server.REAL_AVG[p][c]) for c in CONDITIONS for p in people]
            else:
                eeg = [(p, c, len(server.REAL[p][c]) // 2, server.REAL[p][c][len(server.REAL[p][c]) // 2]) for c in CONDITIONS for p in people]
            for instructions in (True, False):
                w.writerows(run(pid, eeg, True, instructions))
            w.writerows(run(pid, [(p, "state_off", "", None) for p in people], False, False))
            f.flush(); print(f"prompt {pid + 1}/{len(PROMPTS)} done", flush=True)

if __name__ == "__main__":
    if "--plots-only" not in sys.argv:
        generate()
    if "--no-plots" not in sys.argv:
        from eval_plots import draw
        draw(CSV, PLOTS, "each whole recording averaged" if AVERAGE else "one 8 second window per recording")
