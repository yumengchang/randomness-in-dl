"""
Backend for "The Dice Inside the Model" — an interactive demonstration of
randomness in deep learning.

Serves four endpoints, one per module of the site:

  POST /api/generate      Module A. Sample the model with explicit control
                          over temperature, top-p, top-k and seed.
  POST /api/distribution  Module B. Estimate the model's next-token
                          distribution empirically by sampling one token
                          many times at a fixed temperature.
  POST /api/seed          Module C. Show that a fixed seed makes stochastic
                          decoding bit-for-bit reproducible.
  GET  /api/gsm8k         Module D. Serve the self-consistency results
                          measured offline by run_experiment.py.

Run with:  uvicorn app:app --reload --port 8000
"""

import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Optional

import numpy as np
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = os.environ.get("MODEL", "qwen3.5:4b")
ROOT = Path(__file__).parent
RAW_RESULTS = ROOT / "results" / "gsm8k_raw.jsonl"

app = FastAPI(title="Randomness in Deep Learning")


# --------------------------------------------------------------------------
# Ollama wrapper
# --------------------------------------------------------------------------

def generate(prompt: str,
             temperature: float = 0.8,
             seed: Optional[int] = None,
             top_p: float = 0.9,
             top_k: int = 40,
             num_predict: int = 160) -> str:
    """Call the local Ollama server. Raises on transport failure."""
    options = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "num_predict": num_predict,
    }
    if seed is not None:
        options["seed"] = seed

    response = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": options,
    }, timeout=300)
    response.raise_for_status()
    return response.json()["response"].strip()


def fail(message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=503)


OLLAMA_DOWN = (
    "Can't reach Ollama on localhost:11434. Open the Ollama app, "
    "then try again."
)


# --------------------------------------------------------------------------
# Module A — sampling playground
# --------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    prompt: str
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 40
    seed: Optional[int] = None
    num_predict: int = 160
    n: int = 3


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    started = time.time()
    outputs: List[str] = []
    try:
        for _ in range(max(1, min(req.n, 5))):
            outputs.append(generate(
                req.prompt,
                temperature=req.temperature,
                seed=req.seed,
                top_p=req.top_p,
                top_k=req.top_k,
                num_predict=req.num_predict,
            ))
    except requests.RequestException:
        return fail(OLLAMA_DOWN)

    unique = len(set(outputs))
    return {
        "outputs": outputs,
        "unique": unique,
        "identical": unique == 1,
        "seconds": round(time.time() - started, 1),
        "model": MODEL,
    }


# --------------------------------------------------------------------------
# Module B — empirical next-token distribution
# --------------------------------------------------------------------------

class DistributionRequest(BaseModel):
    prompt: str
    temperature: float = 1.0
    n_samples: int = 20


@app.post("/api/distribution")
def api_distribution(req: DistributionRequest):
    """Sample a single token many times to reconstruct the distribution.

    Ollama does not expose per-token log-probabilities, so instead of
    reading the distribution off the model we estimate it the way a
    physicist would estimate a loaded die: roll it repeatedly and count.
    """
    n = max(4, min(req.n_samples, 60))
    started = time.time()
    tokens: List[str] = []
    try:
        for _ in range(n):
            token = generate(
                req.prompt,
                temperature=req.temperature,
                num_predict=1,
                top_k=0,
                top_p=1.0,
            )
            tokens.append(token if token else "\u2205")
    except requests.RequestException:
        return fail(OLLAMA_DOWN)

    counts = Counter(tokens)
    probs = np.array([c / n for c in counts.values()])
    entropy = float(-(probs * np.log2(probs)).sum())

    return {
        "counts": [{"token": t, "count": c} for t, c in counts.most_common()],
        "n_samples": n,
        "distinct": len(counts),
        "entropy_bits": round(entropy, 3),
        "seconds": round(time.time() - started, 1),
    }


# --------------------------------------------------------------------------
# Module C — seed reproducibility
# --------------------------------------------------------------------------

class SeedRequest(BaseModel):
    prompt: str
    temperature: float = 1.0
    seed: int = 42
    runs: int = 3


@app.post("/api/seed")
def api_seed(req: SeedRequest):
    runs = max(2, min(req.runs, 4))
    try:
        fixed = [generate(req.prompt, temperature=req.temperature,
                          seed=req.seed) for _ in range(runs)]
        free = [generate(req.prompt, temperature=req.temperature)
                for _ in range(runs)]
    except requests.RequestException:
        return fail(OLLAMA_DOWN)

    return {
        "fixed": {
            "outputs": fixed,
            "distinct": len(set(fixed)),
            "reproducible": len(set(fixed)) == 1,
        },
        "free": {
            "outputs": free,
            "distinct": len(set(free)),
            "reproducible": len(set(free)) == 1,
        },
        "seed": req.seed,
        "temperature": req.temperature,
    }


# --------------------------------------------------------------------------
# Module D — self-consistency results measured offline
# --------------------------------------------------------------------------

_gsm8k_cache = None


def majority_vote(preds):
    valid = [p for p in preds if p is not None]
    return Counter(valid).most_common(1)[0][0] if valid else None


def compute_gsm8k():
    if not RAW_RESULTS.exists():
        return None

    rng = np.random.default_rng(0)
    by_temp = defaultdict(lambda: defaultdict(list))
    gold = {}
    for line in RAW_RESULTS.open():
        r = json.loads(line)
        by_temp[r["temperature"]][r["idx"]].append(r)
        gold[r["idx"]] = r["gold"]

    greedy = by_temp.get(0.0, {})
    greedy_acc = (sum(recs[0]["correct"] for recs in greedy.values())
                  / len(greedy)) if greedy else None

    series = []
    for t in sorted(by_temp):
        if t == 0.0:
            continue
        problems = by_temp[t]
        flat = [r for recs in problems.values() for r in recs]
        curve = []
        for k in range(1, 9):
            scores = []
            for idx, recs in problems.items():
                preds = [r["pred"] for r in recs]
                if len(preds) < k:
                    continue
                hits = sum(
                    majority_vote(
                        [preds[i] for i in
                         rng.choice(len(preds), k, replace=False)]
                    ) == gold[idx]
                    for _ in range(400))
                scores.append(hits / 400)
            curve.append(round(float(np.mean(scores)), 4))
        series.append({
            "temperature": t,
            "single_sample": round(float(np.mean(
                [r["correct"] for r in flat])), 4),
            "truncation_rate": round(float(np.mean(
                [r["pred"] is None for r in flat])), 4),
            "curve": curve,
        })

    flips = []
    if series:
        best = max(series, key=lambda s: s["curve"][-1])["temperature"]
        for idx in sorted(gold):
            if not greedy or greedy[idx][0]["correct"]:
                continue
            preds = [r["pred"] for r in by_temp[best][idx]]
            if majority_vote(preds) == gold[idx]:
                flips.append({
                    "problem": idx,
                    "gold": gold[idx],
                    "greedy": greedy[idx][0]["pred"],
                    "samples": preds,
                    "vote": majority_vote(preds),
                })

    return {
        "n_problems": len(gold),
        "model": MODEL,
        "greedy_accuracy": round(greedy_acc, 4) if greedy_acc else None,
        "series": series,
        "flips": flips,
    }


@app.get("/api/gsm8k")
def api_gsm8k():
    global _gsm8k_cache
    if _gsm8k_cache is None:
        _gsm8k_cache = compute_gsm8k()
    if _gsm8k_cache is None:
        return JSONResponse(
            {"error": "No results yet. Run run_experiment.py first."},
            status_code=404)
    return _gsm8k_cache


@app.get("/api/health")
def api_health():
    try:
        requests.get("http://localhost:11434/api/tags", timeout=5)
        return {"ollama": True, "model": MODEL}
    except requests.RequestException:
        return {"ollama": False, "model": MODEL}


# --------------------------------------------------------------------------
# Static site
# --------------------------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
