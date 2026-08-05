import json
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
by_temp = defaultdict(lambda: defaultdict(list))
gold = {}

for line in open("results/gsm8k_raw.jsonl"):
    r = json.loads(line)
    by_temp[r["temperature"]][r["idx"]].append(r)
    gold[r["idx"]] = r["gold"]

def vote(preds):
    valid = [p for p in preds if p is not None]
    return Counter(valid).most_common(1)[0][0] if valid else None

def sc_acc(problems, k):
    scores = []
    for idx, recs in problems.items():
        preds = [r["pred"] for r in recs]
        if len(preds) < k:
            continue
        hits = sum(
            vote([preds[i] for i in rng.choice(len(preds), k, replace=False)]) == gold[idx]
            for _ in range(500))
        scores.append(hits / 500)
    return float(np.mean(scores))

greedy = by_temp[0.0]
g_acc = sum(r[0]["correct"] for r in greedy.values()) / len(greedy)
print(f"\nProblems: {len(gold)}")
print(f"Greedy (T=0.0) accuracy: {g_acc:.3f}\n")
print(f"{'T':>5} {'single':>8} {'trunc':>7} {'SC@4':>7} {'SC@8':>7}")

curves = {}
for t in sorted(by_temp):
    if t == 0.0:
        continue
    probs = by_temp[t]
    flat = [r for recs in probs.values() for r in recs]
    single = np.mean([r["correct"] for r in flat])
    trunc = np.mean([r["pred"] is None for r in flat])
    accs = [sc_acc(probs, k) for k in range(1, 9)]
    curves[t] = accs
    print(f"{t:>5} {single:>8.3f} {trunc:>7.3f} {accs[3]:>7.3f} {accs[7]:>7.3f}")

best = max(curves, key=lambda t: curves[t][7])
print(f"\nBest temperature: {best}  (SC@8 = {curves[best][7]:.3f})")
print("Problems where greedy fails but majority voting succeeds:")
for idx in sorted(gold):
    if greedy[idx][0]["correct"]:
        continue
    preds = [r["pred"] for r in by_temp[best][idx]]
    if vote(preds) == gold[idx]:
        print(f"  p{idx}: greedy={greedy[idx][0]['pred']} -> vote={vote(preds)} "
              f"(gold={gold[idx]}) from {preds}")

plt.figure(figsize=(7, 4.5))
for t in sorted(curves):
    plt.plot(range(1, 9), curves[t], marker="o", label=f"T = {t}")
plt.axhline(g_acc, color="black", linestyle="--", label=f"Greedy ({g_acc:.3f})")
plt.xlabel("Number of sampled reasoning chains (k)")
plt.ylabel("Accuracy")
plt.title("Self-consistency on GSM8K (qwen3.5:4b, 50 problems)")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("results/fig_accuracy_vs_k.png", dpi=160)
print("\nSaved results/fig_accuracy_vs_k.png")