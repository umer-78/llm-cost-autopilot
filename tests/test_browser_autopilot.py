"""The live page routes with a JavaScript port (docs/autopilot-core.js) of the router saved in
docs/router.json, and replays the recorded questions in docs/questions.json. These tests rebuild that router
in scikit-learn, compare the two, and check that the page lands on the README's numbers."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from autopilot.data import output_tokens
from autopilot.features import Features
from autopilot.router import Registry, Router

DOCS = Path(__file__).resolve().parents[1] / "docs"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node.js")
FILE = json.loads((DOCS / "router.json").read_text())
DATA = json.loads((DOCS / "data.json").read_text())
SAMPLES = json.loads((DOCS / "samples.json").read_text())


def port(script, payload=None):
    read = "".join(f"const {name} = JSON.parse(fs.readFileSync({json.dumps(str(DOCS / f'{file}.json'))}, 'utf8'));\n" for name, file in (("saved", "router"), ("asked", "questions")))
    code = (f"import * as port from {json.dumps((DOCS / 'autopilot-core.js').as_uri())};\nimport fs from 'node:fs';\n{read}"
            f"const input = JSON.parse(fs.readFileSync(0, 'utf8')), router = new port.Router(saved), rows = new port.Rows(asked);\nconsole.log(JSON.stringify((() => {{ {script} }})()));")
    out = subprocess.run([NODE, "--input-type=module", "-e", code], input=json.dumps(payload), capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout)


def saved_router():
    """The page's router, rebuilt from the file the page downloads."""
    f = Features(FILE["tasks"])
    f.vec.min_df = 1
    f.vec.fit([" ".join(FILE["words"])])
    f.vec.vocabulary_ = {w: i for i, w in enumerate(FILE["words"])}
    f.vec.idf_ = np.array(FILE["idf"])
    reg = Registry(FILE["models"], {n: (i / 1e6, o / 1e6) for n, (i, o) in FILE["price"].items()}, FILE["frontier"])
    router = Router(reg, 0.84)
    for n in reg.names:
        m = LogisticRegression()
        m.classes_, m.coef_, m.intercept_ = np.array([0, 1]), np.array([FILE["weights"][n]]), np.array([FILE["bias"][n]])
        router.models[n] = m
    return f, router


@needs_node
def test_the_port_gives_every_model_the_same_chance():
    f, router = saved_router()
    cases = [(s["question"], s["task"]) for s in SAMPLES] + [("", "gsm8k"), ("What is 2+2?", "math"), ("Où est la bibliothèque ? naïve café", "mmlu"), ("the " * 1500, "legalbench"), ("Zxqv plok", "openbookqa")]
    js = port("return input.map(([q, t]) => router.chances(q, t));", cases)
    want = router.chances(f.transform([q for q, _ in cases], [t for _, t in cases]))
    for n in FILE["models"]:
        assert [c[n] for c in js] == pytest.approx(list(want[n]), abs=1e-6)
    x = f.transform([q for q, _ in cases], [t for _, t in cases])
    picks = port("return input.map(([q, t]) => { const p = router.chances(q, t); return port.pick(router.models, (m) => p[m], 0.84); });", cases)
    assert picks == [name for name, _ in router.route(x)]


@needs_node
@pytest.mark.parametrize("registry", list(DATA["registries"]))
def test_the_page_lands_on_the_measured_results(registry):
    g = DATA["registries"][registry]
    js = port("""const { names, frontier } = input, price = router.price, c = port.tune(rows, price, names, frontier), run = (choose) => port.measure(rows, 'test', price, choose);
        return { order: port.cheapestFirst([...names].reverse(), price), confidence: c, router: run((i) => rows.route(i, { names, confidence: c })), frontier: run(() => frontier), curve: port.curve(rows, 'test', price, names).map((x) => [x.confidence, x.accuracy, x.per1000]) };""",
              {"names": g["models"], "frontier": g["frontier"]})
    assert js["order"] == g["models"] and js["confidence"] == g["router"]["confidence"]
    assert js["frontier"]["n"] == g["test_questions"]
    assert js["frontier"]["accuracy"] == pytest.approx(g["single"][g["frontier"]]["accuracy"], abs=6e-5)
    assert js["router"]["accuracy"] == pytest.approx(g["router"]["accuracy"], abs=6e-4)      # chances are saved to four decimals
    assert js["router"]["per1000"] == pytest.approx(g["router"]["per_1000"], abs=2e-3)
    for t in js["router"]["tasks"]:
        assert t["right"] / t["n"] == pytest.approx(g["router"]["by_task"][t["name"]]["router"], abs=3e-3)
    for (c, acc, per), want in zip(js["curve"], g["router"]["curve"], strict=True):
        assert c == want["confidence"]
        assert (acc, per) == (pytest.approx(want["accuracy"], abs=1e-3), pytest.approx(want["per_1000"], abs=3e-3))


def test_answers_with_no_recorded_tokens_are_not_free():
    assert output_tokens(128.0, "whatever it wrote") == 128
    assert output_tokens(0.0, "x" * 330) == 100
    assert output_tokens(0.0, "B") == 1 and output_tokens(0.0, "") == 0
    asked = json.loads((DOCS / "questions.json").read_text())
    assert min(np.mean(asked["out"][n]) for n in ("gemini-1.5-flash", "deepseek-v3")) > 10


def test_features_learn_only_from_the_questions_they_are_given():
    f = Features(["a", "b"], words=50)
    f.vec.min_df = 1
    f.fit(["how many apples", "how many pears"])
    x = f.transform(["how many bananas", ""], ["b", "a"]).toarray()
    n = len(f.vec.vocabulary_)
    assert x.shape == (2, n + 3) and "bananas" not in f.vec.vocabulary_
    assert list(x[0, n:n + 2]) == [0, 1] and x[0, -1] == pytest.approx(np.log1p(3) / 8) and not x[1, :n].any()
