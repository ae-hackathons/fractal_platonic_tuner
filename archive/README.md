# Archive: early pilots and detours

Nothing here feeds the main result. It is kept so the record is complete.

- `phase1_smoke.py`: the first synthetic-signal smoke test. Code only, no result is claimed from it.
- `extract_real.py`, `decode_real.py`, `llm_real.py`, with `registers.npz`, `positions_loso.npy` and
  `llm_real_results.json`: a pilot on OpenNeuro ds007262 (18 people, seven arithmetic difficulty levels).
  Pooled AUC for the easiest versus hardest level was 0.61. Run the scripts from inside this folder.
- `pilot/`: the same pilot's positions and replies as plain tables, read by `audit.py`.
- `email/`: an exploratory detour into a mock email approval task. It used no real emails or tools, and it
  does not bear on the EEG question.
