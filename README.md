# LLM Cost Autopilot

[![CI](https://github.com/umer-78/llm-cost-autopilot/actions/workflows/ci.yml/badge.svg)](https://github.com/umer-78/llm-cost-autopilot/actions/workflows/ci.yml)

[![LLM Cost Autopilot: the live demo](.github/preview.jpg)](https://umer-78.github.io/llm-cost-autopilot/)

**Live demo:** https://umer-78.github.io/llm-cost-autopilot/

Sends each question to the cheapest AI model likely to answer it correctly, and keeps the expensive
one for the questions that need it. On 2,197 test questions it **got as many right as GPT-4o (77.9%
against 77.6%) for 23% of the money**, and for 12% when DeepSeek-V3 is allowed.

## The live page

- **Watch it sort real questions.** Paper planes leave a control tower for five or six model islands.
  Each plane is a recorded question, and the coins on each island are what its answers cost.
- **Type your own question.** The fitted router runs in your browser: it shows every model's chance of
  getting your question right, and which one it would pick.
- **Set how sure it must be.** One slider re-runs all 2,197 questions, so you can trade money for accuracy.
- **Change the prices or drop a model.** It re-tunes on the training half, then measures on the other half.

No question you type leaves the page, and no model is called: the answers were recorded by
[HELM Lite](https://crfm.stanford.edu/helm/lite/), and the page says so.

| Laptop | Phone |
|---|---|
| ![Change the models allowed and the prices, and the whole test re-runs](docs/screens/lab.jpg) | ![The same page on a phone](docs/screens/phone.jpg) |

## Results

4,551 questions from GSM8K, MATH, MMLU, MedQA, OpenBookQA and LegalBench, half to learn from and half
to measure on:

| Strategy (US providers) | Right | $ per 1,000 questions | Saving |
|---|---|---|---|
| everything to GPT-4o | 77.6% | 3.64 | - |
| **learned router** | **77.9%** | **0.83** | **77.1%** |
| two cheaper models, GPT-4o when they disagree | 77.6% | 2.34 | 35.8% |
| one fixed model per task | 78.5% | 2.48 | 31.8% |
| always the cheapest that was right (needs the answers) | 88.7% | 0.44 | 87.9% |

- The difference to GPT-4o is +0.3 points, with a 95% interval of -1.0 to +1.6: a tie, not a win.
- With DeepSeek-V3 the router gets 77.7% right at $0.45 (87.8% saved). DeepSeek-V3 alone does slightly
  better: 78.6% at $0.38. If one cheap model is that good for your work, use it and skip the router.
- Full tables: [`results/bench.md`](results/bench.md).

Two faults in the recorded data, found while building this page:

- **HELM stored 0 output tokens for Gemini and DeepSeek**, which made them look cheaper than they are.
  The bench now estimates those tokens from the answer's length.
- **Gemini's maths answers were cut at the first line break.** Where a final answer survived it was right
  97% of the time, otherwise 26%. So its 33% on GSM8K measures the recording, not the model.

## How it works

- **Data** ([`autopilot/data.py`](autopilot/data.py)): HELM's answers, marks and token counts for six
  models, downloaded on the first run. A hash of each question's id decides its half.
- **Router** ([`autopilot/router.py`](autopilot/router.py)): one logistic regression per model predicts
  the chance of a right answer from the question's words, its task and its length
  ([`features.py`](autopilot/features.py)). It picks the cheapest model above a confidence level, or the
  most likely one when none is. The confidence is tuned on the training half only.
- **Prices** ([`autopilot/models.yaml`](autopilot/models.yaml)): list prices from early 2025 times HELM's
  token counts.
- **Service** ([`autopilot/service.py`](autopilot/service.py)): `POST /v1/chat/completions` picks the model
  and names it in `X-Routed-Model`; also `GET /v1/models`, `GET /v1/stats`, `PUT /v1/routing-config`.
- **Page** ([`docs/autopilot-core.js`](docs/autopilot-core.js)): the same router in JavaScript. A test runs
  both on the same questions and fails if one choice or chance differs.

## Run

```bash
pip install -e '.[dev]'
pytest -q --cov=autopilot  # 21 tests, no download needed
python -m autopilot bench  # downloads HELM's results (about 65 MB) and prints the tables
python -m autopilot demo   # the same, and rebuilds the live page's data in docs/
python -m autopilot gate   # fails if the router drops a point below GPT-4o or saves 5 points less than before
npm install --no-save puppeteer-core@24 axe-core@4 && node tests/page.mjs   # the live page in a real browser
```

To look at the page on your own computer, run `python -m http.server -d docs` and open http://localhost:8000.

## Limits

- These are exam questions with worked examples in the prompt, not real customer traffic.
- The prices are from early 2025. Only their ratios change where a question goes.
- A router needs marked answers to learn from. Here HELM has them; in production you would re-ask the
  expensive model on a sample and compare.

MIT licence. HELM's results and the question sets keep their own licences. The page shows 40 questions,
only from sets whose licences allow it.
