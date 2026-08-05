# The Dice Inside the Model

An interactive demonstration of the role of randomness in deep learning, built on a
locally hosted language model served through [Ollama](https://ollama.com).

A language model does not choose its next word. It computes a probability distribution
over the vocabulary and samples from it. This project exposes that sampling step as a set
of controls, then measures what happens to task accuracy when the model is allowed to
sample many times instead of once.

## Modules

| | Module | What it shows |
|---|---|---|
| A | Hold the die | Temperature, top-p and top-k reshape the distribution before sampling. Identical prompts produce different outputs. |
| B | See the die's faces | The next-token distribution, estimated empirically by sampling a single token repeatedly. Entropy rises with temperature. |
| C | Freeze the die | A fixed seed makes stochastic decoding bit-for-bit reproducible without making it deterministic. |
| D | Roll it eight times | Self-consistency on GSM8K: one random sample is worse than greedy decoding, eight samples aggregated by majority vote are better. |

## Headline result

Measured on 50 GSM8K problems with `qwen3.5:4b`:

| Decoding strategy | Accuracy |
|---|---|
| Greedy (T = 0, deterministic) | 92.0% |
| One random sample (T = 0.7) | 85.3% |
| Eight random samples, majority vote (T = 0.7) | **98.0%** |

Randomness alone hurts. Randomness plus aggregation helps. The gain costs eight times the
inference compute, and the accuracy curve is nearly flat beyond k = 4.

## Requirements

- macOS, Linux or Windows with Python 3.10+
- [Ollama](https://ollama.com/download) installed and running
- Roughly 4 GB of free disk space for the model

## Setup

```bash
git clone <this-repo>
cd randomness-in-dl

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

ollama pull qwen3.5:4b
```

Confirm Ollama is serving:

```bash
curl http://localhost:11434/api/tags
```

## Running the site

```bash
uvicorn app:app --port 8000
```

Open <http://localhost:8000>. The status pill at the top of the page turns green when the
backend can reach Ollama.

Modules A, B and C call the model live, so each takes a few seconds to a minute depending
on hardware. Module D reads results measured offline.

## Reproducing the GSM8K experiment

Module D reads `results/gsm8k_raw.jsonl`. That file is produced by:

```bash
mkdir -p data results
curl -o data/gsm8k_test.jsonl \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl

python run_experiment.py --n 50 --k 8 --temps 0.0 0.4 0.7 1.0 \
  --out results/gsm8k_raw.jsonl
```

This issues 1250 generations. On an M3 MacBook Air it took roughly eight hours, with
throughput degrading from about 4 s to about 24 s per generation as the machine thermally
throttled. The script appends to the output file after every generation and skips
completed work on restart, so it can be interrupted freely.

Then produce the figures and summary metrics:

```bash
python analyze.py
```

For a faster run, reduce the scope:

```bash
python run_experiment.py --n 20 --k 4 --temps 0.0 0.7 --out results/gsm8k_raw.jsonl
```

## Files

```
app.py               FastAPI backend; wraps Ollama and serves the four endpoints
ollama_client.py     Thin client exposing temperature, top-p, top-k and seed
run_experiment.py    Batch GSM8K sampling, resumable, appends JSONL
analyze.py           Computes self-consistency curves and writes figures
static/index.html    The site: markup, styling and interaction in one file
data/                GSM8K test set (downloaded)
results/             Raw generations, summary metrics, figures
```

## Choosing a different model

```bash
MODEL=qwen3.5:9b uvicorn app:app --port 8000
```

Any Ollama model works. Smaller models make the self-consistency effect larger, since they
make more independent errors for voting to average away.

## Notes and limitations

- Ollama does not expose per-token log-probabilities, so module B estimates the
  distribution by repeated sampling rather than reading it directly. The estimate is noisy
  at low sample counts.
- The GSM8K evaluation uses 50 problems, a subset chosen for compute reasons. Results are
  indicative rather than conclusive.
- Answers are extracted only from an explicit `#### <number>` marker. Generations that run
  past the token limit produce no answer and are excluded from voting rather than guessed
  at; the truncation rate is reported alongside accuracy as a cost of high temperature.
- All inference is local. Nothing is sent off the machine.
