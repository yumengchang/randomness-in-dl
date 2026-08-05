"""
Self-consistency experiment on GSM8K.

For each problem we sample k independent chains of thought at a given
temperature, then take a majority vote over the extracted answers.
Hypothesis: majority voting over stochastic samples beats a single
greedy (deterministic) decode.

Results are appended to a JSONL file after every generation, so the run
can be interrupted and resumed without losing work.
"""

import argparse
import json
import os
import re
import time

from ollama_client import generate

DATA_PATH = "data/gsm8k_test.jsonl"

PROMPT_TEMPLATE = (
    "Solve the following math problem. Show your reasoning concisely, "
    "in at most five short steps. Do not restate the problem.\n"
    "End your response with the final numeric answer on its own line, "
    "in exactly this format: #### <answer>\n\n"
    "Problem: {question}\n"
)


def load_problems(n):
    problems = []
    with open(DATA_PATH) as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            row = json.loads(line)
            problems.append({
                "idx": i,
                "question": row["question"],
                "gold": extract_answer(row["answer"]),
            })
    return problems


def extract_answer(text):
    """Strictly extract the number following the '####' marker.

    Returns None if the marker is absent, which usually means the
    generation was truncated. Guessing a number in that case would
    inject false answers into the dataset, so we refuse to guess.
    """
    match = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    if not match:
        return None
    raw = match.group(1).replace(",", "").rstrip(".")
    try:
        value = float(raw)
    except ValueError:
        return None
    return int(value) if value == int(value) else value


def load_done(path):
    """Return the set of job ids already present in the output file."""
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["job_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--temps", type=float, nargs="+",
                        default=[0.0, 0.4, 0.7, 1.0])
    parser.add_argument("--out", default="results/gsm8k_raw.jsonl")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    problems = load_problems(args.n)
    done = load_done(args.out)

    jobs = []
    for p in problems:
        for t in args.temps:
            # Greedy decoding is deterministic, so one sample suffices.
            k = 1 if t == 0.0 else args.k
            for s in range(k):
                job_id = f"{p['idx']}_{t}_{s}"
                if job_id not in done:
                    jobs.append((job_id, p, t, s))

    total = len(jobs)
    print(f"Problems: {len(problems)} | already done: {len(done)} "
          f"| jobs to run: {total}")
    if total == 0:
        print("Nothing to do.")
        return

    start = time.time()
    n_truncated = 0
    with open(args.out, "a") as fout:
        for n, (job_id, p, t, s) in enumerate(jobs, 1):
            prompt = PROMPT_TEMPLATE.format(question=p["question"])
            try:
                output = generate(prompt, temperature=t,
                                  num_predict=args.max_tokens)
            except Exception as exc:
                print(f"[{n}/{total}] ERROR on {job_id}: {exc}")
                continue

            pred = extract_answer(output)
            if pred is None:
                n_truncated += 1

            record = {
                "job_id": job_id,
                "idx": p["idx"],
                "temperature": t,
                "sample": s,
                "gold": p["gold"],
                "pred": pred,
                "correct": pred is not None and pred == p["gold"],
                "no_answer": pred is None,
                "n_chars": len(output),
                "output": output,
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()

            elapsed = time.time() - start
            eta = elapsed / n * (total - n)
            mark = "OK " if record["correct"] else (
                "CUT" if pred is None else "BAD")
            print(f"[{n}/{total}] {mark} T={t} p{p['idx']} "
                  f"pred={pred} gold={p['gold']} "
                  f"| {elapsed/n:.1f}s/gen ETA {eta/60:.0f}min")

            if args.verbose:
                print("-" * 60)
                print(output)
                print("-" * 60)

    print(f"\nDone in {(time.time() - start)/60:.1f} min | "
          f"no-answer (likely truncated): {n_truncated}/{total}")


if __name__ == "__main__":
    main()
