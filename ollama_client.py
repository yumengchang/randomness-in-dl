"""
Ollama client for the "Randomness in Deep Learning" project.

Wraps the local Ollama HTTP API so that every randomness knob
(temperature, top_p, top_k, seed) is exposed as a plain Python argument.
Every other module in this project is built on top of generate().
"""

import requests

URL = "http://localhost:11434/api/generate"
MODEL = "qwen3.5:4b"


def generate(prompt, temperature=0.8, seed=None, top_p=0.9, top_k=40,
             num_predict=128):
    """Generate text with the local Ollama model.

    Args:
        prompt:      the input text.
        temperature: softmax temperature. 0.0 = greedy (deterministic),
                     higher = more random.
        seed:        RNG seed. Fixing it makes sampling reproducible.
                     None means a fresh random seed each call.
        top_p:       nucleus sampling threshold.
        top_k:       top-k truncation.
        num_predict: max tokens to generate.

    Returns:
        The generated text as a stripped string.
    """
    options = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "num_predict": num_predict,
    }
    if seed is not None:
        options["seed"] = seed

    response = requests.post(URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": options,
    }, timeout=300)
    response.raise_for_status()
    return response.json()["response"].strip()


if __name__ == "__main__":
    prompt = "Describe a sunset over the ocean in one sentence."

    print("=" * 60)
    print("DEMO 1: Fixed seed (seed=42, temperature=1.0)")
    print("Expected: all three outputs identical -> reproducibility")
    print("=" * 60)
    for i in range(3):
        print(f"[run {i+1}] {generate(prompt, temperature=1.0, seed=42)}")

    print()
    print("=" * 60)
    print("DEMO 2: No fixed seed (temperature=1.0)")
    print("Expected: three different outputs -> stochastic decoding")
    print("=" * 60)
    for i in range(3):
        print(f"[run {i+1}] {generate(prompt, temperature=1.0)}")

    print()
    print("=" * 60)
    print("DEMO 3: Temperature sweep on a familiar creative task")
    print("Note: this task has a highly concentrated token distribution,")
    print("so temperature has little visible effect. See DEMO 4.")
    print("=" * 60)
    for t in [0.0, 0.5, 1.0, 1.5]:
        print(f"[T={t}] {generate(prompt, temperature=t)}")

    print()
    print("=" * 60)
    print("DEMO 4: Temperature is task-dependent")
    print("Expected: creative task benefits from high T,")
    print("          arithmetic task degrades at high T")
    print("=" * 60)

    creative = ("Invent a name for a color that has never existed, "
                "and describe it in one sentence.")
    factual = "What is 17 * 24? Reply with the number only."

    print("--- Creative task (no single correct answer) ---")
    for t in [0.0, 1.5]:
        for i in range(3):
            print(f"[T={t}, run {i+1}] {generate(creative, temperature=t)}")

    print()
    print("--- Arithmetic task (correct answer = 408) ---")
    for t in [0.0, 1.5]:
        for i in range(5):
            out = generate(factual, temperature=t, num_predict=20)
            mark = "CORRECT" if "408" in out else "WRONG  "
            print(f"[T={t}, run {i+1}] {mark} | {out}")
