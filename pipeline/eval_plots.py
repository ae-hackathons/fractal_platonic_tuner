"""Summary statistics and the two plots for eval_eeg.csv.

Each plot has two panels (adapt instruction on / off) on one shared, zero-based scale.
Every row is one condition: the average over 10 prompts x 10 people, with a 95% interval
from resampling people (the 10 unseen people are the independent units, not the 100 replies).
"""
import csv
import numpy as np

ROWS = [("rest", "Real EEG, rest", "#257de0"), ("arithmetic", "Real EEG, arithmetic", "#f47230"),
        ("shuffled", "Arithmetic EEG, scrambled translator", "#00b894"), ("state_off", "No state sent", "#8a8a8a")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

def load(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if not int(r["finished"]):
            continue
        for inst in (("on", "off") if r["instructions"] == "n/a" else (r["instructions"],)):
            out.setdefault((r["condition"], inst), []).append(
                dict(subject=int(r["subject"]), prompt=int(r["prompt_id"]), reads=r["reads"],
                     adaptation_phrases=float(r["adaptation_phrases"]), reading_grade=float(r["reading_grade"]),
                     answer_words=float(r["answer_words"]), mentions=float(r["thinking_mentions_state"])))
    return out

def by_person(rows, metric):
    people = sorted({r["subject"] for r in rows})
    return np.array([np.mean([r[metric] for r in rows if r["subject"] == p]) for p in people])

def interval(values, rng, n=5000):
    """Mean and 95% interval from resampling people."""
    boots = rng.choice(values, size=(n, len(values))).mean(1)
    return values.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)

def summarize(data, verbose=True):
    rng, res = np.random.default_rng(0), {}
    for metric in ("adaptation_phrases", "reading_grade", "answer_words", "mentions"):
        for inst in ("on", "off"):
            for cond, *_ in ROWS:
                res[metric, inst, cond] = interval(by_person(data[cond, inst], metric), rng)
            for a, b in (("arithmetic", "rest"), ("arithmetic", "shuffled"), ("arithmetic", "state_off")):
                # the same 10 people appear in every EEG condition, so compare person by person
                res[metric, inst, a + "-" + b] = interval(by_person(data[a, inst], metric) - by_person(data[b, inst], metric), rng)
    if verbose:
        for metric in ("adaptation_phrases", "reading_grade", "answer_words", "mentions"):
            for inst in ("on", "off"):
                print(f"\n{metric}, instruction {inst}")
                for key in [c for c, *_ in ROWS] + ["arithmetic-rest", "arithmetic-shuffled", "arithmetic-state_off"]:
                    m, lo, hi = res[metric, inst, key]
                    flag = "  <- interval excludes 0" if "-" in key and (lo > 0 or hi < 0) else ""
                    print(f"  {key:22s} {m:7.2f}  [{lo:6.2f}, {hi:6.2f}]{flag}")
        print("\nwhat the model read, per person:")
        for cond in ("rest", "arithmetic", "shuffled"):
            reads = {r["subject"]: r["reads"] for r in data[cond, "on"]}
            print(f"  {cond:11s}", {w: sum(v == w for v in reads.values()) for w in sorted(set(reads.values()))})
        for inst in ("on", "off"):
            pooled = [r for c in ("rest", "arithmetic", "shuffled") for r in data[c, inst]]
            for metric in ("adaptation_phrases", "reading_grade"):
                groups = {w: [r[metric] for r in pooled if r["reads"] == w] for w in ("resting quietly", "calculating mentally")}
                print(f"  instruction {inst}, {metric}: " + ", ".join(f"read as {w} {np.mean(v):.2f} (n={len(v)})" for w, v in groups.items()))
    return res

def finding(res, metric, phrase):
    """phrase(d) words the arithmetic-minus-rest difference, e.g. '0.7 more simplifying phrases per reply than'."""
    parts, clear = [], []
    for inst, label in (("on", "Told to adapt"), ("off", "With no instruction")):
        d, lo, hi = res[metric, inst, "arithmetic-rest"]
        _, slo, shi = res[metric, inst, "arithmetic-shuffled"]
        clear.append(lo > 0 or hi < 0)
        beats_control = "" if slo > 0 or shi < 0 else ",\nbut the scrambled control does the same"
        parts.append(f"{label}, {phrase(d)} replies to rest EEG{beats_control}." if clear[-1]
                     else f"{label}, replies to arithmetic and rest EEG are not reliably different.")
    if not any(clear):
        return "Replies to arithmetic and rest EEG are not reliably different,\nwith or without the instruction."
    return "\n".join(parts)

def draw_one(res, metric, title, xlabel, path, source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 11})
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.1), sharex=True, gridspec_kw=dict(hspace=0.42))
    top = max(res[metric, inst, c][2] for inst in ("on", "off") for c, *_ in ROWS) * 1.22
    for ax, inst, heading in zip(axes, ("on", "off"), ("Told to adapt to the state", "State only, no instruction")):
        for y, (cond, label, color) in enumerate(ROWS):
            m, lo, hi = res[metric, inst, cond]
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot([m], [y], "o", color=color, ms=9, mec="white", mew=2, zorder=3)
            ax.text(hi + top * 0.015, y, f"{m:.1f}", va="center", ha="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_yticks(range(len(ROWS)), [label for _, label, _ in ROWS], color=INK)
        ax.set_ylim(len(ROWS) - 0.4, -0.6); ax.set_xlim(0, top)
        ax.set_title(heading, loc="left", fontsize=11, fontweight="bold", color=INK, pad=6)
        ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED); ax.tick_params(axis="y", labelcolor=INK)
        for s in ax.spines.values(): s.set_visible(False)
    axes[1].set_xlabel(xlabel, color=MUTED)
    fig.suptitle(title, x=0.02, y=0.985, ha="left", va="top", fontsize=12, fontweight="bold", color=INK, linespacing=1.4)
    fig.text(0.02, 0.012, "Dot is the average over 10 prompts and 10 people the translator never saw. Line is the 95% interval from resampling people.\n"
             f"Qwen3-0.6B, EEGMAT Subject26 to 35, {source}. \"No state sent\" is the same baseline in both panels.",
             fontsize=8.5, color=MUTED, va="bottom", linespacing=1.5)
    fig.subplots_adjust(left=0.36, right=0.95, top=0.775, bottom=0.175)
    fig.savefig(path, dpi=200, facecolor="white"); plt.close(fig)

def draw(csv_path, paths, source="one 8 second window per recording"):
    res = summarize(load(csv_path))
    draw_one(res, "adaptation_phrases", finding(res, "adaptation_phrases", lambda d: f"replies to arithmetic EEG use {abs(d):.1f} {'more' if d > 0 else 'fewer'} simplifying phrases than"),
             "Simplifying and reassuring phrases per reply", paths[0], source)
    draw_one(res, "reading_grade", finding(res, "reading_grade", lambda d: f"replies to arithmetic EEG read {abs(d):.1f} school grades {'higher' if d > 0 else 'lower'} than"),
             "Reading level of the reply (Flesch-Kincaid school grade)", paths[1], source)
    print("\nwrote", *paths)

if __name__ == "__main__":
    draw("results/eval_eeg.csv", ("results/eval_adaptation.png", "results/eval_reading_grade.png"))
