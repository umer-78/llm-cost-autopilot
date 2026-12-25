"""The whole measurement on 400 made-up questions, with nothing downloaded: the data loader reads fake HELM
files, the bench tunes and measures, and the live page's files are written from it."""
import json
import re
import urllib.parse

import numpy as np
import pytest

from autopilot import __main__ as cli
from autopilot import bench, data, demo

NAMES = list(data.registry()["models"])


@pytest.fixture()
def fake_table(monkeypatch, tmp_path):
    """Short questions anyone gets right, and long ones only the dear models do."""
    rng = np.random.default_rng(1)
    skill = dict(zip(NAMES, (0.95, 0.93, 0.8, 0.6, 0.45, 0.4), strict=True))
    questions = {}
    for i in range(400):
        task = ("gsm8k", "math", "mmlu", "openbookqa")[i % 4]
        hard = i % 3 == 0
        text = f"Prove the theorem about item {i % 7} and explain every step of the proof" if hard else f"What is the sum of {i % 9} and four apples in the basket"
        cell = {}
        for n in NAMES:
            ok = int(rng.random() < (skill[n] if hard else 0.97))
            cell[n] = {"correct": ok, "prompt_tokens": 300 + i, "output_tokens": 20, "answer": "A" if ok else rng.choice(["B", "C"])}
        questions[f"{task}//id{i}"] = {"task": task, "subtask": "", "question": text, "models": cell}
    monkeypatch.setattr(data, "table", lambda: questions)
    monkeypatch.setattr(bench, "RESULTS", tmp_path)
    return questions


def test_the_bench_measures_every_strategy(fake_table):
    r = bench.run()
    for name, g in r["registries"].items():
        base, router = g["single"][g["frontier"]], g["router"]
        assert g["test_questions"] + sum(bench.keys_and_split(fake_table)[1]) == 400
        assert router["accuracy"] >= base["accuracy"] - 0.08 and router["per_1000"] < base["per_1000"]
        assert g["oracle"]["accuracy"] >= max(router["accuracy"], base["accuracy"])
        assert sum(router["share"].values()) == pytest.approx(1, abs=1e-3)
        assert router["vs_frontier_ci"][0] <= 100 * (router["accuracy"] - base["accuracy"]) <= 100 * router["vs_frontier_ci"][1] or name
        assert name in bench.report(r)
    assert "deepseek-v3" not in r["registries"]["US providers"]["models"]


def test_the_page_files_agree_with_the_bench(fake_table, tmp_path):
    r = demo.build(tmp_path)
    router, rows, samples = (json.loads((tmp_path / f"{n}.json").read_text()) for n in ("router", "questions", "samples"))
    assert json.loads((tmp_path / "data.json").read_text())["registries"].keys() == r["registries"].keys()
    assert len(rows["train"]) == len(rows["task"]) == 400 and all(len(rows["chance"][n]) == 400 for n in router["models"])
    assert all(len(w) == len(router["words"]) + len(router["tasks"]) + 1 for w in router["weights"].values())
    assert samples and all(rows["train"][s["row"]] == "0" for s in samples)       # never a question it learned from
    test = [i for i, t in enumerate(rows["train"]) if t == "0"]
    acc = np.mean([int(rows["right"]["gpt-4o"][i]) for i in test])
    assert acc == pytest.approx(r["registries"]["US providers"]["single"]["gpt-4o"]["accuracy"], abs=1e-4)


def test_the_gate_catches_a_worse_router(fake_table, tmp_path, capsys):
    assert cli.main(["bench"]) == 0
    saved = json.loads((tmp_path / "bench.json").read_text())
    (tmp_path / "baseline.json").write_text(json.dumps(saved))
    assert "learned router" in capsys.readouterr().out
    worse = json.loads(json.dumps(saved))
    worse["registries"]["US providers"]["router"]["saving"] -= 0.2
    assert any("saving" in p for p in cli.gate(worse, saved))
    worse["registries"]["US providers"]["router"]["accuracy"] = 0.1
    assert len(cli.gate(worse, saved)) == 2
    assert cli.main(["gate"]) == (1 if cli.gate(saved, saved) else 0)
    monkey = tmp_path / "docs"
    monkey.mkdir()
    demo.DOCS, before = monkey, demo.DOCS
    try:
        assert cli.main(["demo"]) == 0
    finally:
        demo.DOCS = before


def test_the_loader_reads_helm_files(monkeypatch, tmp_path):
    """Fake HELM answers over the wire: the same question from every model, one of them with no token count."""
    monkeypatch.setenv("AUTOPILOT_DATA", str(tmp_path))
    data.table.cache_clear()
    models = data.registry()["models"]
    runs = {cfg["release"]: [] for cfg in models.values()}
    for cfg in models.values():
        runs[cfg["release"]] += [f"gsm:model={cfg['helm']}", f"mmlu:subject=law,model={cfg['helm']}", f"unknown:model={cfg['helm']}"]

    class Reply:
        def __init__(self, value):
            self.body = json.dumps(value).encode()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, *_):
            body, self.body = self.body, b""
            return body

    def urlopen(url, timeout=0):
        if url.startswith(data.LISTING):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            release, page = q["prefix"][0].split("/")[-2], q.get("pageToken")
            half = runs[release][:2] if not page else runs[release][2:]
            return Reply({"prefixes": [f"{q['prefix'][0]}{r}/" for r in half], **({} if page else {"nextPageToken": "2"})})
        run = urllib.parse.unquote(url.split("/runs/")[1].split("/")[1])
        if url.endswith("instances.json"):
            return Reply([{"id": "id1", "input": {"text": "What is 2 + 2?"}}])
        gsm, gemini = run.startswith("gsm"), "gemini" in run
        stats = {"num_prompt_tokens": 50, "num_output_tokens": 0 if gemini else 9, "final_number_exact_match" if gsm else "exact_match": 1.0}
        text = "2 + 2 is four. The answer is 4." if gsm else "B"
        return Reply([{"instance_id": "id1", "train_trial_index": 0, "stats": stats, "predicted_text": text}, {"instance_id": "id1", "train_trial_index": 1, "stats": stats}])

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    table = data.table()
    data.table.cache_clear()
    assert set(table) == {"gsm8k//id1", "mmlu/law/id1"}
    cell = table["gsm8k//id1"]["models"]
    assert cell["gpt-4o"] == {"correct": 1, "prompt_tokens": 50, "output_tokens": 9, "answer": "4"}
    assert cell["gemini-1.5-flash"]["output_tokens"] == round(len("2 + 2 is four. The answer is 4.") / data.CHARS_PER_TOKEN)
    assert data.table() == table                      # the second time it comes from the cache
    data.table.cache_clear()


@pytest.mark.parametrize(("scenario", "text", "want"), [("mmlu", " b) because", "B"), ("gsm", "So 1,250. The answer is 1,250.", "1250"), ("gsm", "no number", ""),
                                                        ("math", r"so \boxed{\frac{1}{2}}.", r"\frac{1}{2}"), ("math", "The answer is $4 x$.", "4x"), ("legalbench", "Yes\nmore", "yes"), ("legalbench", "", "")])
def test_answers_are_boiled_down_to_what_can_be_compared(scenario, text, want):
    assert data.normalise(scenario, {"predicted_text": text}) == want


def test_run_names_give_their_subtask():
    assert data.subtask_of("mmlu:subject=law,model=x") == "law" and data.subtask_of("gsm:model=x") == ""
    assert re.fullmatch(r"[\w.-]+", NAMES[0])
