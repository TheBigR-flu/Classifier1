# Algorithmic Attitudes: Political Video Classifier

Part of **Algorithmic Attitudes**, a high school research project on whether TikTok feeds pull viewers toward political content and toward one side.
This pipeline labels each video in a feed two ways: is it political, and if so, which way does it lean?
It runs on local open-weight models (Qwen2.5 through Ollama), so no participant data leaves the researcher's computer.

## How it works

```
video text ──► 1. TF-IDF gate ──► 2. political check (7B) ──► 3. stance (14B) ──► label
                  drops clearly        yes / no / adjacent        targets + attitudes
                  non-political                │                  → Pro/Anti, Dem/Rep,
                  videos cheaply               ▼                    Neutral, Unclear
                                      2b. RESCUE: second look            │
                                      for low-text videos                ▼
                                      the check rejected         4. CASCADE: if the 14B
                                                                 abstains, use creator
                                                                 history, then a fallback
```

| Stage | File | Model | What it does |
| --- | --- | --- | --- |
| 1. Gate | `pipeline_v5.py` | TF-IDF + logistic regression | Keeps videos with P(political) ≥ 0.2; trained on an outside labeled dataset |
| 2. Political check | `pipeline_v5.py`, `prompts/p4_v2.txt` | qwen2.5:7b | Political, not political, or adjacent (gender, race, crime topics) |
| 2b. Rescue | `rescue.py`, `prompts/p4_v5rescue.txt` | qwen2.5:7b | Second look at short-caption videos the check rejected |
| 3. Stance | `pipeline_v5.py`, `prompts/p6_v4tac_14b.txt` | qwen2.5:14b | Names each target and the attitude toward it; `v4_parsers.py` maps targets to parties and turns them into a lean |
| 4. Cascade | `cascade.py`, `prompts/p6_v2.txt` | — / qwen2.5:7b | Fills abstentions from the creator's history, then a simpler fallback prompt |

Helpers: `llm_label.py`, `keywords.py`, `build_creator_table.py`.
Scoring: `score_human.py`, `compare_models.py`.
Runs: `run_final_bigrescue.ps1` is the exact frozen run; `run_demo.ps1` + `demo_view.py` run it on new videos.

## Results

Tested once on a sealed half of 481 hand-coded videos, after every choice was frozen on the other half (Dec 5, 2026).

| Measure | Model | Note |
| --- | --- | --- |
| Political F1 | 0.87 | Precision 0.96, recall 0.80 |
| Agreement with hand codes, political (Cohen's κ) | 0.83 | Two human coders: 0.86 |
| Left recall / precision | 0.60 / 0.71 | |
| Right recall / precision | 0.71 / 0.78 | |
| Error in a feed's left share / right share | 2.0 / 1.0 points | What the study measures |
| Stance κ (5 classes) | 0.40 | Humans: 0.70 |

**Known weaknesses**

- Fine-grained stance is much weaker than humans; lean (left/right) is the reliable output.
- It overcalls "Anti" stances: 71% of political videos vs 50% in the hand codes.
- On ordinary feeds, where political videos are rare, recall was 0.25 in a small check (n = 24).

## Run it

```
pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct
ollama pull qwen2.5:14b
python pipeline_v5.py my_videos.jsonl out.jsonl --pol-prompt prompts/p4_v2.txt --stance-prompt prompts/p6_v4tac_14b.txt --model qwen2.5:14b
```

**Model note:** `pipeline_v5.py` sends both the political check and the stance step to the one `--model`.
In the frozen test run, the political answers came from earlier cached qwen2.5:7b calls (LLM answers are cached by
prompt and video) and only the stance step ran on qwen2.5:14b. A fresh run with `--model qwen2.5:14b`, as above,
uses 14B for both steps, which is slower and has not been scored.

Input: one JSON line per video with `video_id` and `text`, as produced by the
[metadata retriever](https://github.com/TheBigR-flu/DataRetrieverPublic).
The gate needs a labeled training set to fit; see `pipeline_v5.py`.

## Data

No data is in this repository: not participants' feeds, not hand codes, not creator tables built from them.
The gate's training set is an outside labeled dataset of TikTok videos, used under its own terms:
  
  Ibrahim, Hazem, et al. “Systematic Partisan Content Skews in TikTok during the 2024 US Elections.” Nature, vol. 654, no. 8120, Springer Science and Business Media LLC, May 2026, pp. 1004–11, https://doi.org/10.1038/s41586-026-10447-1.
‌


## AI use disclosure

The code and prompt wording were written by Claude (Anthropic) at Ronan Waters's direction and reviewed by him.
Ronan designed the study, the codebook and the stance categories, hand-coded the 1,144 videos used to test it,
chose between model versions, and ran every test.
Every prompt is recorded in the project's AI prompt log (rows 63–70), as the ISEF Generative AI rules require.
Models: Qwen2.5 7B and 14B. 

  Qwen, et al. Qwen2.5 Technical Report. 2412.15115v2, 19 Dec. 2024, https://arxiv.org/abs/2412.15115v2. arXiv.
‌

