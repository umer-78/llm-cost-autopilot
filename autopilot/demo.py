"""python -m autopilot demo   run the bench and write everything the live page needs into docs/:

data.json        the measured strategies, as in the README
router.json      the fitted router: vocabulary, weights and settings, small enough to download
questions.json   one row per question: each model's predicted chance, whether it was right, and its
                 tokens, with no question text. Training rows carry out-of-fold chances, so the page
                 can tune a confidence the way the bench does and then measure it on the other half.
samples.json     40 of the questions in full, from the sets whose licences allow it
"""
import json
import warnings

import numpy as np

from . import bench

DOCS = bench.ROOT / "docs"
SAMPLED = ("gsm8k", "math", "mmlu", "openbookqa")   # MIT, MIT, MIT and Apache 2.0


def router_file(kept):
    router, f = kept["measured"]["any provider"][1], kept["features"]
    words = sorted(f.vec.vocabulary_, key=f.vec.vocabulary_.get)
    names = router.registry.names
    return {"words": words, "idf": [round(float(v), 4) for v in f.vec.idf_], "tasks": f.tasks, "models": names, "strength": kept["strength"],
            "weights": {n: [round(float(v), 4) for v in router.models[n].coef_[0]] for n in names},
            "bias": {n: round(float(router.models[n].intercept_[0]), 5) for n in names},
            "price": {n: [round(1e6 * v, 4) for v in router.registry.price[n]] for n in names}, "frontier": router.registry.frontier,
            "confidence": {name: g[0]["router"]["confidence"] for name, g in kept["measured"].items()}}


def question_rows(kept):
    """(row file, sample file), in the order of the bench's keys."""
    table, keys, train = kept["table"], kept["keys"], kept["train"]
    router = kept["measured"]["any provider"][1]
    names, tasks = router.registry.names, kept["features"].tasks
    fitted = router.chances(kept["x"])
    chance = {n: np.array(fitted[n]) for n in names}
    for n in names:
        chance[n][train] = kept["oof"][n]
    cell = lambda k, n: table[k]["models"][n]
    rows = {"models": names, "tasks": tasks, "train": "".join(str(int(t)) for t in train), "task": "".join(str(tasks.index(table[k]["task"])) for k in keys),
            "chance": {n: [round(10_000 * float(v)) for v in chance[n]] for n in names},
            "right": {n: "".join(str(cell(k, n)["correct"]) for k in keys) for n in names},
            "in": {n: [cell(k, n)["prompt_tokens"] for k in keys] for n in names}, "out": {n: [cell(k, n)["output_tokens"] for k in keys] for n in names}}
    samples = []
    for task in SAMPLED:
        mine = [i for i, k in enumerate(keys) if not train[i] and table[k]["task"] == task and 40 <= len(table[k]["question"]) <= 230 and "\\" not in table[k]["question"]]
        # an even mix: questions a cheap model got right, and ones it got wrong
        cheap = [sorted((i for i in mine if cell(keys[i], names[0])["correct"] == ok), key=lambda i: keys[i][::-1]) for ok in (1, 0)]
        for i in [*cheap[0][:5], *cheap[1][:5]]:
            k = keys[i]
            samples.append({"row": i, "task": task, "question": table[k]["question"].replace("$", "") if task == "math" else table[k]["question"], "answers": {n: cell(k, n)["answer"][:40] for n in names}})
    return rows, samples


def build(out=None):
    out = out or DOCS
    kept: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        r = bench.run(kept)
        rows, samples = question_rows(kept)
    write = lambda name, value, **kw: (out / name).write_text(json.dumps(value, ensure_ascii=False, **kw))
    write("data.json", {k: r[k] for k in ("questions", "tasks", "prices", "registries")}, indent=1)
    write("router.json", router_file(kept), separators=(",", ":"))
    write("questions.json", rows, separators=(",", ":"))
    write("samples.json", samples, indent=1)
    return r
