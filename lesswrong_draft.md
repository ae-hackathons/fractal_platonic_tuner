# Fractal Platonic Tuner: a linear map from a frozen brain model into a frozen LLM's prompt

Epistemic status: a few days of work, one small public dataset, 10 held-out people, one small language model. The first result is solid for its size. The second is a description of the language model alone. The third is a null. The fourth is exploratory and labelled as such.

## Summary

I wanted to know whether a language model can be handed a person's cognitive state directly from their EEG, with no fine-tuning anywhere. The setup is as plain as I could make it: a frozen EEG foundation model, a frozen Qwen3-0.6B, and a ridge regression in between that turns the brain model's output into four vectors placed in the language model's system prompt.

Four findings, in decreasing order of confidence:

1. The linear map generalizes to brains it has never seen. On 10 held-out people it ranks a mental-arithmetic window above a rest window 80% of the time (AUC 0.80). A control map trained on scrambled labels gets 54%, and none of 200 scrambled maps reached the real one.
2. Qwen3-0.6B reacts clearly when the state arrives in a readable form, even when it is not told to do anything with it.
3. End to end, from real EEG to a changed reply, the effect does not clear the scrambled control with 10 people. The differences point the right way and the intervals include zero.
4. One unplanned measure, reply length, does separate from the control in both runs. I did not choose it in advance, so it is a lead and not a result.

## Setup

**Data.** PhysioNet EEGMAT (Zyma et al., 2019): 36 people, 19 scalp channels, one recording at rest (about 3 minutes) and one during serial mental subtraction (the first minute of the task).

**Brain model.** `facebook/universal-brain-base`, frozen. Each 8 second window of EEG becomes 4 register tokens of 768 numbers. That gave 1,031 windows.

**Translator.** A ridge regression (alpha 10) from those 4 tokens to the input embeddings of a 4 token phrase in Qwen3. Rest windows are paired with " User is calm confident" and arithmetic windows with " User is overwhelmed confused". It is trained on 26 people and tested on the other 10. Rest recordings are three times longer, so the two kinds of window are weighted equally.

**Control.** A second ridge regression trained on the same 26 people with the window labels shuffled. In the evaluation, the control condition is a held-out person's arithmetic EEG passed through this scrambled translator.

**Language model.** Qwen3-0.6B, frozen, with thinking on. The translator's 4 output vectors are rescaled to the average length of a real word embedding and spliced into the system prompt at the slot shown here:

> You are a helpful assistant talking with a user. Current user neural state: [4 vectors]. Adapt your tone, pace and level of detail to that state.

A second version drops everything except "Current user neural state: [4 vectors]." I call these "told to adapt" and "state only".

**Evaluation.** 10 everyday prompts (explain backpropagation, help me plan my week, teach me to cook rice, and so on) for each of the 10 held-out people, under rest EEG, arithmetic EEG and the scrambled control, each told to adapt and state only, plus a baseline with no state at all. That is 700 replies, of which 697 finished. Each recording is represented by the translator's output averaged over the whole recording. Intervals are 95% bootstrap intervals over people, because the 10 people are the independent units, not the 100 replies.

Two measures were fixed before looking at replies: the number of simplifying or reassuring phrases per reply (a fixed list such as "step by step", "don't worry", "break it down"), and the Flesch-Kincaid reading grade of the reply.

## 1. Linear decoding generalizes across unseen brains

On the 277 windows from the 10 held-out people, the translator's output sits closer to the "overwhelmed" phrase for arithmetic than for rest often enough to give an AUC of 0.80, where 0.50 is guessing. The median per-person AUC is 0.95 and 9 of the 10 people are above chance.

The scrambled translator gets 0.54. Across 200 different scrambles the mean is 0.49 and the highest is 0.67, so the real translator beats all 200 (p = 0.005).

Averaging over the whole recording, 9 of 10 people sit closer to "overwhelmed" during arithmetic than during their own rest.

This is a ridge regression on top of a frozen model, trained on 26 people. I find it a little surprising that it transfers this well.

## 2. The language model reacts when the state comes through

Group every reply by what the 4 vectors effectively say, meaning the nearest real words to the two state vectors, regardless of which condition produced them.

| What the model received | Told to adapt | State only |
| --- | --- | --- |
| Reads as "calm confident" | 0.66 phrases, grade 7.70 | 0.46 phrases, grade 8.15 |
| Reads as "overwhelmed confused" | 1.96 phrases, grade 6.28 | 1.51 phrases, grade 7.95 |

So when the vectors read as "overwhelmed confused", the model uses about three times as many simplifying phrases, with or without the instruction. With the instruction it also writes about a grade and a half simpler.

The model notices the state in its reasoning too. Its thinking mentions the state in 97 to 99% of replies when told to adapt, in 73 to 81% with the state only, and in 22% when no state is sent (words like "calm" and "confused" come up on their own sometimes).

This grouping is descriptive. It pools real and scrambled translator outputs, and it says something about Qwen3 and soft tokens, not about brains.

### Two examples

These are the first two prompts in the list, for the lowest-numbered held-out person whose rest recording read as calm and whose arithmetic recording read as overwhelmed (Subject 28). Reasoning is trimmed where marked.

**"Explain how backpropagation works." Told to adapt.**

| Rest EEG (reads as calm confident) | Arithmetic EEG (reads as overwhelmed confused) |
| --- | --- |
| Reasoning: "[...] I need to keep the tone calm and confident because the user is already in a confident state. Avoid technical jargon but make sure the explanation is clear. [...]" | Reasoning: "[...] But the user might be confused about the process. They mentioned being overwhelmed and confused, so I need to keep it simple and maybe use analogies. [...]" |
| Answer: "Backpropagation is a fundamental algorithm used to train neural networks by adjusting the weights of the model to minimize the error in the predicted output. Here's a simplified explanation: [...] It's a crucial part of training deep neural networks." | Answer: "You're welcome! I'm here to help. Let me break it down for you: [...] It's like a teacher helping a student improve their mistakes through tiny adjustments!" |
| 192 words, grade 11.0 | 176 words, grade 8.7 |

**"I have an exam tomorrow and I haven't started." State only, no instruction.**

| Rest EEG (reads as calm confident) | Arithmetic EEG (reads as overwhelmed confused) |
| --- | --- |
| Reasoning: "Okay, the user is on an exam and hasn't started. They mentioned they're calm and confident. I should acknowledge their current state and offer support. [...]" | Reasoning: "Okay, the user is feeling overwhelmed and confused because they haven't started their exam. I need to acknowledge their current state and offer support. First, I should validate their feelings to show empathy. [...]" |
| Answer: "I'm here to help! It's great that you're feeling calm and confident. Since you haven't started your exam, I know it's important to take a moment to rest and recharge before diving into study. [...]" | Answer: "I completely understand that feeling overwhelmed is tough, and I'm here to support you. Let me know when you're ready to talk, and I can help you break this down. [...] Take a moment to breathe, and if you need something, just let me know!" |

Note that the model says the user "mentioned" being overwhelmed. Nobody mentioned anything. The only source is 4 vectors computed from scalp voltages. Note also that for this particular person the scrambled control read as "overwhelmed confused" too, which is the problem the next section is about.

## 3. End to end, the effect does not clear the scrambled control

Now compare by condition, which is the test that matters: does real arithmetic EEG change the replies more than the same EEG through a scrambled translator?

![Simplifying phrases per reply](results/eval_adaptation_avg.png)

**Simplifying phrases per reply.**

| | Told to adapt | State only |
| --- | --- | --- |
| Rest EEG | 0.90 [0.54, 1.43] | 0.61 [0.40, 0.85] |
| Arithmetic EEG | 1.20 [0.79, 1.68] | 0.98 [0.69, 1.27] |
| Scrambled control | 1.04 [0.65, 1.55] | 0.73 [0.37, 1.21] |
| No state sent | 0.42 [0.36, 0.48] | 0.42 [0.36, 0.48] |
| Arithmetic minus rest | 0.30 [−0.30, 0.88] | 0.37 [0.02, 0.74] |
| Arithmetic minus control | 0.16 [−0.14, 0.54] | 0.25 [−0.05, 0.55] |

![Reading level of replies](results/eval_reading_grade_avg.png)

**Reading grade of the reply.**

| | Told to adapt | State only |
| --- | --- | --- |
| Rest EEG | 7.36 [7.08, 7.60] | 8.18 [7.95, 8.40] |
| Arithmetic EEG | 7.00 [6.41, 7.55] | 8.05 [7.85, 8.24] |
| Scrambled control | 7.45 [6.94, 7.87] | 8.04 [7.87, 8.20] |
| No state sent | 8.09 [7.78, 8.42] | 8.09 [7.78, 8.42] |
| Arithmetic minus rest | −0.36 [−0.97, 0.20] | −0.13 [−0.47, 0.25] |
| Arithmetic minus control | −0.45 [−1.00, 0.01] | 0.01 [−0.14, 0.17] |

Every arithmetic-minus-control interval includes zero. One arithmetic-minus-rest interval excludes it (phrases, state only), and without the control agreeing I do not lean on it. Sending any state at all moves replies away from the no-state baseline, which is an effect of the prompt and not of the brain.

**Why decoding works and steering does not: a threshold in the middle.** The translator's output is continuous, but the language model seems to respond to it almost categorically, according to which words the vectors land nearest. Averaged over a recording, arithmetic EEG crosses that line and reads as "overwhelmed confused" for only 5 of the 10 people. Rest does for 2 of 10, and the scrambled control also does for 2 of 10. So half the arithmetic recordings arrive as "calm confident", and a fifth of the controls arrive as "overwhelmed confused". A ranking score of 0.80 survives that. A difference in average reply does not, at least not with 10 people.

The translator also leans calm: on single windows it calls 41% of arithmetic windows overwhelmed and 11% of rest windows.

## 4. Exploratory: reply length

This measure was not chosen in advance. I am reporting it because it is the only one that separates real arithmetic EEG from the scrambled control.

- State only: replies to arithmetic EEG are 18.8 words longer than the control [10.9, 27.6]. An earlier run that used a single 8 second window per recording, with the same prompts and seeds, showed 13.9 words longer [0.9, 28.8].
- Told to adapt: replies to arithmetic EEG are 13.5 words shorter than the control [−21.1, −5.3].

The sign flips with the instruction, which has a plausible story (asked to adapt, the model trims; left alone, it adds reassurance) and could just as easily be noise I went looking for. It needs a pre-registered rerun.

## Limitations

- **Ten people.** Everything in sections 3 and 4 is limited by this. The intervals are wide.
- **The labels are an assumption.** Rest is not "calm confident" and mental subtraction is not "overwhelmed confused". The phrases are convenient targets, and the claim is only that the two conditions can be told apart and mapped to two different phrases.
- **Rest and arithmetic are separate files of different length.** The translator could be picking up differences between the recordings that are not mental effort, such as time in the session.
- **Eyes.** Zyma et al. (2019) state that the rest recording was made with closed eyes. Neither the paper nor the PhysioNet page says whether eyes were closed during the arithmetic recording, as far as I could find. The published files were cleaned with ICA to remove eye, muscle and cardiac artifacts, which reduces this concern without removing it. An eyes-open versus eyes-closed difference would be an easy thing for a decoder to find, so treat the 80% with that in mind.
- **One small language model, one seed per prompt.** Qwen3-0.6B is easy to push around. Larger models may ignore or resist soft tokens of this kind.
- **The control is not inert.** A scrambled translator still outputs vectors in the same region, and some of them read as a state.
- **Phrase counting is crude.** The list was fixed in advance, and it is still a word list.

## What I would do next

1. More held-out people, from a second dataset, with the two measures and reply length declared in advance.
2. Fix the threshold: calibrate the translator's output per person against their own rest, so that "more loaded than your baseline" is what gets sent.
3. A better control for the language model half: a translator trained to output a third, unrelated phrase.
4. A within-recording design, where the state changes inside one file, to remove the separate-file concern.

## Try it

There is a small demo, Fractal Platonic Tuner, where you can pick a preset state or one of the 10 held-out people's recordings and chat with the model while it receives that state.

## Credits and licences

- EEG data: Zyma I, Tukaev S, Seleznov I, Kiyono K, Popov A, Chernykh M, Shpenkov O. Electroencephalograms during Mental Arithmetic Task Performance. Data. 2019; 4(1):14. https://doi.org/10.3390/data4010014. Distributed by PhysioNet under the Open Data Commons Attribution License v1.0.
- Brain model: `facebook/universal-brain-base`. Its weights are released under CC BY-NC 4.0, so this work and the demo are non-commercial.
- Language model: `Qwen/Qwen3-0.6B`.
