// A JavaScript port of autopilot/features.py, router.py and the parts of bench.py that measure a setting,
// so the page routes real prompts and replays the recorded questions under any rule. router.json holds the
// fitted router; tests/test_browser_autopilot.py checks both sides agree.
export const PARITY = 0.005, GRID = Array.from({ length: 30 }, (_, i) => +(0.4 + 0.02 * i).toFixed(2)), MAX_CHARS = 2000;

const words = (text) => text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
export class Router {
  constructor(file) { Object.assign(this, file); this.index = new Map(file.words.map((w, i) => [w, i])); }
  /** The words it knows in this prompt, weighted: [[index, weight], ...], as scikit-learn's TfidfVectorizer gives them. */
  features(question) {
    const w = words([...question].slice(0, MAX_CHARS).join('')), seen = new Map();
    for (const g of [...w, ...w.slice(1).map((x, i) => `${w[i]} ${x}`)]) { const i = this.index.get(g); if (i !== undefined) seen.set(i, (seen.get(i) || 0) + 1); }
    const v = [...seen].map(([i, n]) => [i, (1 + Math.log(n)) * this.idf[i]]), norm = Math.sqrt(v.reduce((a, [, x]) => a + x * x, 0)) || 1;
    return v.map(([i, x]) => [i, x / norm]);
  }
  /** Each model's chance of getting this prompt right. */
  chances(question, task) {
    const v = this.features(question), n = this.words.length, t = this.tasks.indexOf(task), length = Math.log1p(question.split(/\s+/).filter(Boolean).length) / 8;
    return Object.fromEntries(this.models.map((m) => { const w = this.weights[m]; return [m, 1 / (1 + Math.exp(-(v.reduce((a, [i, x]) => a + x * w[i], this.bias[m] + (t < 0 ? 0 : w[n + t]) + w[n + this.tasks.length] * length))))]; }));
  }
  /** The words that moved one model's chance the most, for the "why" line. */
  because(question, model, k = 3) { return this.features(question).map(([i, x]) => [this.words[i], x * this.weights[model][i]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, k); }
}
export const cost = (price, tokensIn, tokensOut) => (tokensIn * price[0] + tokensOut * price[1]) / 1e6;
/** Cheapest first, by the price of a typical request: 1,000 tokens in, 200 out. */
export const cheapestFirst = (names, price) => [...names].sort((a, b) => cost(price[a], 1000, 200) - cost(price[b], 1000, 200));
/** The rule: the cheapest model likely enough to be right, else the one most likely to be. */
export function pick(names, chance, confidence) {
  let best = names[0];
  for (const n of names) { if (chance(n) >= confidence) return n; if (chance(n) > chance(best)) best = n; }
  return best;
}

/** The recorded questions, one row each: questions.json. */
export class Rows {
  constructor(file) {
    Object.assign(this, { models: file.models, tasks: file.tasks, task: file.task, bits: file.right, chance: file.chance, tokensIn: file.in, tokensOut: file.out, train: [], test: [] });
    for (let i = 0; i < file.train.length; i++) this[file.train[i] === '1' ? 'train' : 'test'].push(i);
  }
  right(m, i) { return this.bits[m][i] === '1'; }
  cost(m, i, price) { return cost(price[m], this.tokensIn[m][i], this.tokensOut[m][i]); }
  route(i, { names, confidence }) { return pick(names, (m) => this.chance[m][i] / 10000, confidence); }
}
/** Everything a rule did on one half: `choose(row)` names the model each question goes to. */
export function measure(rows, half, price, choose) {
  const out = { n: rows[half].length, right: 0, cost: 0, share: {}, tasks: rows.tasks.map((name) => ({ name, n: 0, right: 0, cost: 0 })) };
  for (const i of rows[half]) {
    const m = choose(i), ok = rows.right(m, i), c = rows.cost(m, i, price), t = out.tasks[+rows.task[i]];
    out.right += ok; out.cost += c; out.share[m] = (out.share[m] || 0) + 1;
    t.n++; t.right += ok; t.cost += c;
  }
  out.accuracy = out.right / out.n; out.per1000 = (1000 * out.cost) / out.n;
  return out;
}
/** The router at every confidence on the grid. */
export const curve = (rows, half, price, names) => GRID.map((confidence) => ({ confidence, ...measure(rows, half, price, (i) => rows.route(i, { names, confidence })) }));
/** The lowest confidence that stays within half a point of the big model on the training half. */
export function tune(rows, price, names, frontier) {
  const target = measure(rows, 'train', price, () => frontier).accuracy - PARITY;
  return curve(rows, 'train', price, names).find((c) => c.accuracy >= target)?.confidence ?? GRID.at(-1);
}
