"""Every measurement in the README, on HELM questions split in half by a hash of their id:
the router learns from one half and is measured on the other.

Two registries: the five models from US providers (GPT-4o, GPT-4o-mini, Llama 3.1 70B and
8B, Gemini 1.5 Flash), and the same plus DeepSeek-V3, for teams whose rules allow it.
Everything is compared with sending every request to GPT-4o.
"""
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss

from . import data
from .features import Features
from .router import Registry, Router, out_of_fold, pick

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REGISTRIES = {"US providers": ["gpt-4o", "gpt-4o-mini", "llama-3.1-70b", "gemini-1.5-flash", "llama-3.1-8b"],
              "any provider": None}
PARITY = 0.005          # tune for accuracy no more than half a point under the frontier's, on training data
GRID = np.round(np.arange(0.40, 0.981, 0.02), 2)
STRENGTHS = (0.3, 1.0, 3.0, 10.0)


def keys_and_split(table):
    keys = sorted(table)
    half = np.array([int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 2 for k in keys])
    return keys, half == 0, half == 1


def features(table, keys, train):
    """The router's features, with the vocabulary learned from the training half only."""
    tasks = sorted({table[k]["task"] for k in keys})
    questions = [table[k]["question"] for k in keys]
    f = Features(tasks).fit([q for q, t in zip(questions, train, strict=True) if t])
    return f, f.transform(questions, [table[k]["task"] for k in keys]), tasks


def paired_ci(a, b, draws=2000, seed=0):
    """95% bootstrap interval for mean(a) - mean(b) over the same questions."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def tune_strength(table, keys, x, train):
    """How freely the models may weigh single words: the strength whose out-of-fold chances fit the
    training half best (log loss over every model). Returns it with those chances."""
    reg = Registry.from_config(data.registry())
    tr = np.where(train)[0]
    right = {n: np.array([table[keys[i]]["models"][n]["correct"] for i in tr], float) for n in reg.names}
    fits = []
    for strength in STRENGTHS:
        oof = out_of_fold(reg, x[tr], right, strength=strength)
        loss = float(np.mean([log_loss(right[n], oof[n]) for n in reg.names]))
        fits.append((loss, strength, oof))
    _, strength, oof = min(fits, key=lambda f: f[0])
    return strength, oof


@dataclass
class Case:
    """One registry on the questions: who was right, what each answer cost, and the two halves."""
    reg: Registry
    task: np.ndarray               # each question's task
    right: dict                    # model -> 1.0 where it was right
    cost: dict                     # model -> dollars per question
    answer: dict                   # model -> its answer, for comparing two models
    train: np.ndarray
    test: np.ndarray

    @classmethod
    def of(cls, table, keys, train, test, only):
        reg = Registry.from_config(data.registry(), only)
        cell = lambda k, n: table[k]["models"][n]
        return cls(reg, np.array([table[k]["task"] for k in keys]),
                   {n: np.array([cell(k, n)["correct"] for k in keys], float) for n in reg.names},
                   {n: np.array([reg.cost(n, cell(k, n)["prompt_tokens"], cell(k, n)["output_tokens"]) for k in keys]) for n in reg.names},
                   {n: np.array([cell(k, n)["answer"] for k in keys]) for n in reg.names}, np.where(train)[0], np.where(test)[0])

    def follow(self, chosen, rows):
        """What happens when each of these rows goes to the model named for it: (was it right, dollars)."""
        return (np.array([self.right[m][i] for m, i in zip(chosen, rows, strict=True)]),
                np.array([self.cost[m][i] for m, i in zip(chosen, rows, strict=True)]))

    @property
    def target(self):
        """The accuracy a rule must reach on the training half to count as matching the frontier."""
        return self.right[self.reg.frontier][self.train].mean() - PARITY


def per1k(spend):
    return round(1000 * float(np.mean(spend)), 3)


def scored(right, spend):
    return {"accuracy": round(float(np.mean(right)), 4), "per_1000": per1k(spend)}


def oracle(case):
    """The cheapest model that got it right, or the frontier when none did: a ceiling, not a strategy."""
    chosen = [next((n for n in case.reg.names if case.right[n][i]), case.reg.frontier) for i in case.test]
    return scored(*case.follow(chosen, case.test))


def task_map(case):
    """One fixed model per task: the cheapest that matched the frontier on that task in training."""
    mapping, f = {}, case.reg.frontier
    for t in sorted(set(case.task)):
        rows = case.train[case.task[case.train] == t]
        enough = case.right[f][rows].mean() - PARITY
        mapping[str(t)] = next((n for n in case.reg.names if case.right[n][rows].mean() >= enough), f)
    return {"map": mapping, **scored(*case.follow([mapping[case.task[i]] for i in case.test], case.test))}


def tune_confidence(case, oof):
    """The lowest confidence that keeps parity on the training half, judged on out-of-fold chances."""
    for c in GRID:
        if case.follow(pick(case.reg, oof, c), case.train)[0].mean() >= case.target:
            return float(c)
    return float(GRID[-1])


def learned_router(case, x, strength, oof):
    """The router, tuned and fitted on the training half and measured on the other."""
    te, f = case.test, case.reg.frontier
    router = Router(case.reg, tune_confidence(case, oof), strength).fit(x[case.train], {n: case.right[n][case.train] for n in case.reg.names})
    chances = router.chances(x[te])
    curve = [{"confidence": float(c), **scored(*case.follow(pick(case.reg, chances, c), te))} for c in GRID]
    chosen = pick(case.reg, chances, router.confidence)
    right, spend = case.follow(chosen, te)
    base_right, base_spend, task = case.right[f][te], case.cost[f][te], case.task[te]
    by_task = {}
    for t in sorted(set(task)):
        mine = task == t
        by_task[str(t)] = {"router": round(float(right[mine].mean()), 4), "frontier": round(float(base_right[mine].mean()), 4),
                           "per_1000": per1k(spend[mine]), "frontier_per_1000": per1k(base_spend[mine])}
    agrees = np.mean([case.answer[n][i] == case.answer[f][i] for n, i in zip(chosen, te, strict=True)])
    return {"confidence": router.confidence, "strength": strength, **scored(right, spend), "saving": round(1 - float(spend.sum() / base_spend.sum()), 4),
            "vs_frontier_ci": paired_ci(right, base_right), "share": {n: round(float(np.mean(chosen == n)), 4) for n in case.reg.names},
            "by_task": by_task, "curve": curve, "agrees_with_frontier": round(float(agrees), 4)}, router


def cascade(case):
    """Two cheaper models answer; if they agree that answer stands, otherwise the frontier answers too and
    its answer is used. The pair is chosen on the training half: the cheapest that keeps parity, else the
    most accurate."""
    names, f = case.reg.names, case.reg.frontier

    def ask(a, b, rows):
        same = case.answer[a][rows] == case.answer[b][rows]
        return np.where(same, case.right[a][rows], case.right[f][rows]), case.cost[a][rows] + case.cost[b][rows] + np.where(same, 0, case.cost[f][rows]), same

    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if f not in (a, b)]
    tried = [(ask(a, b, case.train), (a, b)) for a, b in pairs]
    ok = [(spend.mean(), pair) for (right, spend, _), pair in tried if right.mean() >= case.target]
    best = min(ok)[1] if ok else max(tried, key=lambda t: t[0][0].mean())[1]
    right, spend, same = ask(*best, case.test)
    return {"pair": list(best), **scored(right, spend), "escalated": round(float(1 - same.mean()), 4), "vs_frontier_ci": paired_ci(right, case.right[f][case.test])}


def run_registry(table, keys, x, train, test, only, strength, oof):
    """(every strategy measured on this registry, the fitted router)"""
    case = Case.of(table, keys, train, test, only)
    te, names = case.test, case.reg.names
    router, fitted = learned_router(case, x, strength, oof)
    return {"models": names, "frontier": case.reg.frontier, "test_questions": len(te),
            "single": {n: scored(case.right[n][te], case.cost[n][te]) for n in names},
            "oracle": oracle(case), "task_map": task_map(case), "router": router, "cascade": cascade(case)}, fitted


def run(keep=None):
    """keep: a dict that receives the fitted parts, for the live page (demo.py)."""
    t0 = time.time()
    table = data.table()
    keys, train, test = keys_and_split(table)
    f, x, tasks = features(table, keys, train)
    strength, oof = tune_strength(table, keys, x, train)
    measured = {name: run_registry(table, keys, x, train, test, only, strength, oof) for name, only in REGISTRIES.items()}
    if keep is not None:
        keep.update(table=table, keys=keys, train=train, features=f, x=x, measured=measured, strength=strength, oof=oof)
    out = {"questions": len(keys), "tasks": {t: sum(table[k]["task"] == t for k in keys) for t in tasks},
           "prices": {n: {"input": m["input_per_million"], "output": m["output_per_million"]} for n, m in data.registry()["models"].items()},
           "registries": {name: m[0] for name, m in measured.items()}}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def pct(v):
    return f"{100 * v:.1f}%"


def report(r):
    lines = []
    for name, g in r["registries"].items():
        f = g["frontier"]
        base = g["single"][f]
        lines += [f"### {name} ({', '.join(g['models'])})", "",
                  "| Strategy | Accuracy | $ per 1,000 requests | Saving vs " + f + " |", "|---|---|---|---|",
                  f"| everything to {f} | {pct(base['accuracy'])} | {base['per_1000']:.3f} | - |"]
        rows = [("learned router (confidence " + str(g["router"]["confidence"]) + ")", g["router"]),
                ("cascade: " + " + ".join(g["cascade"]["pair"]) + ", escalate when they disagree", g["cascade"]),
                ("fixed task-to-model map", g["task_map"]), ("oracle (cheapest model that was right)", g["oracle"])]
        rows += [(f"everything to {n}", g["single"][n]) for n in g["models"] if n != f]
        for label, v in rows:
            lines.append(f"| {label} | {pct(v['accuracy'])} | {v['per_1000']:.3f} | {pct(1 - v['per_1000'] / base['per_1000'])} |")
        rt = g["router"]
        lines += ["", (f"Router against {f} on the same questions: {100 * (rt['accuracy'] - base['accuracy']):+.1f} points "
                      f"(95% interval {100 * rt['vs_frontier_ci'][0]:+.1f} to {100 * rt['vs_frontier_ci'][1]:+.1f}); "
                      f"traffic share {', '.join(f'{n} {pct(s)}' for n, s in rt['share'].items() if s)}."), ""]
    return "\n".join(lines)


def save(r, path=None):
    path = path or RESULTS / "bench.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(r, indent=1, default=float))
