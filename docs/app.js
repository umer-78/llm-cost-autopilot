import { $, bars, esc, fail, int, legend, load, num, pct, put, seg, select, table, usd, xy } from './kit.js';
import { GRID, Router, Rows, cheapestFirst, cost, curve, measure, pick, tune } from './autopilot-core.js';

const live = (globalThis.fxLive ||= {}), files = Promise.all(['data', 'router', 'questions', 'samples'].map((f) => load(`${f}.json`)));
const NAME = { 'gemini-1.5-flash': 'Gemini 1.5 Flash', 'llama-3.1-8b': 'Llama 3.1 8B', 'gpt-4o-mini': 'GPT-4o mini', 'deepseek-v3': 'DeepSeek V3', 'llama-3.1-70b': 'Llama 3.1 70B', 'gpt-4o': 'GPT-4o' };
const TASK = { gsm8k: 'School maths', math: 'Competition maths', mmlu: 'University exams', openbookqa: 'Everyday science', legalbench: 'Legal text' }, BIG = 'gpt-4o', CHINA = 'deepseek-v3';
const HUE = Object.fromEntries(Object.keys(NAME).map((m, i) => [m, `var(--m${i + 1})`]));
live.names = NAME; live.flights = [];
live.ready = files.then(([, r]) => { live.models = r.models; live.price = r.price; }, () => {});

try {
  const [d, file, asked, samples] = await files, router = new Router(file), rows = new Rows(asked), US = file.models.filter((m) => m !== CHINA);

  // ---- the hero: recorded questions, flown under one of three rules ----
  const order = [...rows.test];
  for (let i = order.length - 1, s = 11; i > 0; i--) { s = (s * 1103515245 + 12345) % 2147483648; const j = s % (i + 1); [order[i], order[j]] = [order[j], order[i]]; }
  const conf = file.confidence['US providers'], RULE = { auto: ['Autopilot', (i) => rows.route(i, { names: US, confidence: conf })], big: ['All to GPT-4o', () => BIG], cheap: ['Always the cheapest', () => US[0]] };
  let mode = 'auto', at = 0, right = 0, bigRight = 0, spent = 0, big = 0, owed = 0, last = 0, wait = 0;
  const reset = (m = mode) => { mode = m; at = right = bigRight = spent = big = owed = 0; live.stacks = { spent: 0, big: 0, full: measure(rows, 'test', file.price, () => BIG).cost }; };
  const hold = () => { const say = { auto: `It sends a question to a cheaper model once that model is ${pct(conf, 0)} likely to be right.`, big: 'The safe and expensive way: every question to the best-known model.', cheap: 'Nearly free, and wrong more than a third of the time.' }; put($('#say'), say[mode]); };
  function fly(k) {
    for (; k > 0 && at < order.length; k--) {
      const i = order[at++], m = RULE[mode][1](i), ok = rows.right(m, i);
      right += ok; bigRight += rows.right(BIG, i); spent += rows.cost(m, i, file.price); big += rows.cost(BIG, i, file.price);
      if (at % 8 === 0 && live.flights.length < 12) live.flights.push([m, ok]);
    }
    Object.assign(live.stacks, { spent, big });
  }
  function show() {
    put($('#hRight b'), at ? pct(right / at) : '0%'); put($('#hRightNote'), at ? `right. GPT-4o alone: ${pct(bigRight / at)}` : 'answered right');
    put($('#hSpent b'), usd(spent, 2)); put($('#hBig b'), usd(big, 2)); $('#hSpent').className = mode === 'big' ? '' : 'good'; $('#hRight').className = mode === 'cheap' && at > 80 ? 'bad' : '';
    if (at >= order.length && !live.over) { live.over = true; put($('#say'), mode === 'auto' ? `All ${int(at)} flown. ${pct(right / at)} right against GPT-4o's ${pct(bigRight / at)}, for ${pct(spent / big, 0)} of the cost.` : mode === 'big' ? `All ${int(at)} flown, for ${usd(big, 2)}. Now try the autopilot.` : `All ${int(at)} flown for ${usd(spent, 2)}, and ${int(at - right)} of them wrong.`); }
  }
  reset();
  if (live.steady) fly(700);
  hold(); show();
  $('#modes').innerHTML = Object.entries(RULE).map(([k, [n]]) => `<button type="button" class="fx-act" data-m="${k}" aria-pressed="${k === mode}">${n}</button>`).join('');
  $('#modes').onclick = (e) => { const b = e.target.closest('button'); if (!b) return; live.over = false; reset(b.dataset.m); $('#modes').querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); hold(); show(); };
  requestAnimationFrame(function frame(now) {
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 0.016;
    last = now;
    if (!document.hidden && scrollY < innerHeight * 1.2 && !live.hold) {
      if (at < order.length) { owed += dt * 46; fly(Math.floor(owed)); owed %= 1; if ((wait += dt) > 0.25) { wait = 0; show(); } } else show();
    }
    requestAnimationFrame(frame);
  });

  // ---- where would yours go ----
  const typical = {};
  rows.tasks.forEach((t, k) => { const mine = rows.test.filter((i) => +rows.task[i] === k); typical[t] = Object.fromEntries(rows.models.map((m) => [m, [mine.reduce((a, i) => a + rows.tokensIn[m][i], 0) / mine.length, mine.reduce((a, i) => a + rows.tokensOut[m][i], 0) / mine.length]])); });
  const state = { names: new Set(US), conf, scale: 1, vol: 1e6 }, prices = () => ({ ...file.price, [BIG]: file.price[BIG].map((x) => x * state.scale) });
  let at2 = 0;
  function route() {
    const q = $('#q').value.trim(), t = $('#task').value, p = router.chances(q, t), price = prices(), names = cheapestFirst([...state.names], price), to = pick(names, (m) => p[m], state.conf), real = samples.find((s) => s.question === $('#q').value && s.task === t);
    const per = (m) => 1000 * cost(price[m], ...typical[t][m]), times = per(BIG) / per(to);
    $('#go').innerHTML = !q ? 'Write a question to route.' : `Goes to <b style="color:${HUE[to]}">${NAME[to]}</b>. ${p[to] >= state.conf ? `It is ${pct(p[to], 0)} likely to be right${to === BIG ? ', and nothing cheaper is sure enough' : times > 1.15 ? `, and ${times >= 9.5 ? Math.round(times) : times.toFixed(1)} times cheaper than GPT-4o` : ''}.` : `Nobody clears ${pct(state.conf, 0)}, so it takes the best bet, at ${pct(p[to], 0)}.`}`;
    $('#odds').innerHTML = `<span class="bar-at" style="--at:${100 * state.conf}%"><em>your bar, ${pct(state.conf, 0)}</em></span>` + cheapestFirst(rows.models, price).map((m) => {
      const off = !state.names.has(m), r = real && rows.right(m, real.row);
      return `<div class="od ${m === to && q ? 'to' : ''} ${off ? 'off' : ''}" style="--c:${HUE[m]}"><b>${NAME[m]}</b><span class="tr"><i style="width:${100 * p[m]}%"></i></span><span class="p">${pct(p[m], 0)}</span><small>${off ? 'not allowed' : `${usd(per(m), 2)} per 1,000`}${real ? ` · ${r ? '<ins>really right</ins>' : '<del>really wrong</del>'}` : ''}</small></div>`;
    }).join('');
    const b = q ? router.because(q, to).filter(([, x]) => Math.abs(x) > 0.02) : [];
    put($('#why'), `${b.length ? `Words that moved it most: ${b.map(([w, x]) => `“${w}” ${x > 0 ? 'up' : 'down'}`).join(', ')}. ` : ''}${real ? 'This one is from the recordings, so you can see who really got it right.' : q ? 'Your own question, so nobody knows yet who would get it right.' : ''}`);
  }
  select($('#task'), rows.tasks.map((t) => [t, TASK[t]]), 'gsm8k', () => { if ($('#q').value) route(); });
  const real = (k) => { const s = samples[k]; $('#q').value = s.question; $('#task').value = s.task; route(); };
  $('#q').oninput = route;
  $('#more').onclick = () => { at2 = (at2 + 7) % samples.length; real(at2); };

  // ---- fly it yourself ----
  const VOL = [[1e5, '100,000'], [1e6, '1 million'], [1e7, '10 million']], money = (x) => (x >= 1000 ? `$${int(x)}` : usd(x, x < 10 ? 2 : 0));
  function fresh() {
    const price = prices(), names = cheapestFirst([...state.names], price), frontier = measure(rows, 'test', price, () => BIG), me = measure(rows, 'test', price, (i) => rows.route(i, { names, confidence: state.conf })), line = curve(rows, 'test', price, names), gap = 100 * (me.accuracy - frontier.accuracy), bill = (x) => (x.per1000 * state.vol) / 1000;
    put($('#confV'), pct(state.conf, 0)); $('#conf').value = GRID.indexOf(state.conf);
    $('#out').innerHTML = `<div class="${gap < -1 ? 'bad' : 'good'}"><b>${pct(me.accuracy)}</b>right, ${Math.abs(gap) < 0.05 ? 'the same as' : `${num(Math.abs(gap), 1)} points ${gap > 0 ? 'above' : 'below'}`} GPT-4o</div><div><b>${money(bill(me))}</b>a month, not ${money(bill(frontier))}</div><div class="${me.per1000 < frontier.per1000 ? 'good' : ''}"><b>${pct(1 - me.per1000 / frontier.per1000, 0)}</b>saved</div><div><b>${pct((me.share[BIG] || 0) / me.n, 0)}</b>still goes to GPT-4o</div>`;
    const dot = (m) => { const s = measure(rows, 'test', price, () => m); return { x: s.per1000, y: s.accuracy, label: NAME[m], title: `All to ${NAME[m]}` }; }, series = [{ name: 'Autopilot, at every bar', color: 'var(--accent)', width: 3, points: line.map((c) => ({ x: c.per1000, y: c.accuracy, title: `Bar at ${pct(c.confidence, 0)}` })) }, { name: 'One model for everything', color: 'var(--fx-2)', line: false, dots: 5, points: rows.models.filter((m) => state.names.has(m) || m === BIG).map(dot) }, { name: 'You are here', color: 'var(--good)', line: false, dots: 9, points: [{ x: me.per1000, y: me.accuracy, title: `Bar at ${pct(state.conf, 0)}` }] }];
    xy($('#chart'), { label: 'Share of right answers against cost per 1,000 questions', height: 330, series, x: { log: true, fmt: (v) => usd(v, v < 0.1 ? 2 : v < 1 ? 1 : 0), label: 'cost per 1,000 questions' }, y: { min: 0.45, max: 0.85, fmt: (v) => pct(v, 0), label: 'right' } });
    legend($('#chartKey'), series);
    bars($('#share'), names.map((m) => ({ label: NAME[m], value: (me.share[m] || 0) / me.n, color: HUE[m] })), { max: 1, fmt: (v) => pct(v, 0) });
    table($('#tasks'), [{ key: 't', label: 'Kind' }, { key: 'a', label: 'Autopilot', num: true }, { key: 'b', label: 'GPT-4o', num: true }, { key: 'c', label: 'Saved', num: true }], me.tasks.map((x, k) => ({ t: TASK[x.name], a: pct(x.right / x.n, 0), b: pct(frontier.tasks[k].right / x.n, 0), c: pct(1 - x.cost / frontier.tasks[k].cost, 0) })));
    route();
  }
  $('#conf').oninput = () => { state.conf = GRID[+$('#conf').value]; fresh(); };
  $('#auto').onclick = () => { const price = prices(); state.conf = tune(rows, price, cheapestFirst([...state.names], price), BIG); fresh(); };
  $('#crew').innerHTML = rows.models.map((m) => `<button type="button" class="fx-act" data-m="${m}" aria-pressed="${state.names.has(m)}" ${m === BIG ? 'disabled title="The model to match, so it stays"' : ''} style="--c:${HUE[m]}">${NAME[m]}</button>`).join('');
  $('#crew').onclick = (e) => { const b = e.target.closest('button'), m = b?.dataset.m; if (!m) return; if (state.names.has(m)) state.names.delete(m); else state.names.add(m); b.setAttribute('aria-pressed', String(state.names.has(m))); fresh(); };
  let ready = false;
  seg($('#price'), [[1, 'As listed'], [0.5, 'Halved'], [0.1, 'A tenth']], 1, (v) => { state.scale = +v; if (ready) fresh(); });
  seg($('#vol'), VOL, 1e6, (v) => { state.vol = +v; if (ready) fresh(); });
  ready = true;
  at2 = Math.max(0, samples.findIndex((s) => s.question.startsWith('A bag of buttons')));
  $('#q').value = samples[at2].question; $('#task').value = samples[at2].task;
  fresh();

  // ---- recorded strategies ----
  seg($('#reg'), Object.keys(d.registries).map((k) => [k, k === 'US providers' ? 'Five US models' : 'DeepSeek V3 as well']), 'US providers', (k) => {
    const g = d.registries[k], base = g.single[g.frontier], r = g.router, row = (n, x, o = {}) => ({ n, a: pct(x.accuracy), c: usd(x.per_1000, 2), s: x === base ? '–' : pct(1 - x.per_1000 / base.per_1000, 0), ...o });
    table($('#table'), [{ key: 'n', label: 'Rule' }, { key: 'a', label: 'Right', num: true }, { key: 'c', label: 'Per 1,000', num: true }, { key: 's', label: 'Saved', num: true }], [row('Everything to GPT-4o', base), row('Autopilot', r, { on: true }), row(`Ask ${NAME[g.cascade.pair[0]]} and ${NAME[g.cascade.pair[1]]}, call GPT-4o if they disagree`, g.cascade), row('One fixed model for each kind of question', g.task_map), ...g.models.filter((m) => m !== g.frontier).map((m) => row(`Everything to ${NAME[m]}`, g.single[m])), row('Perfect hindsight', g.oracle)], { hl: (x) => x.on });
    put($('#regSay'), k === 'US providers' ? `The autopilot and GPT-4o tie: the gap is somewhere between ${num(100 * r.vs_frontier_ci[0], 1)} and +${num(100 * r.vs_frontier_ci[1], 1)} points. It gets there for ${pct(r.per_1000 / base.per_1000, 0)} of the money.` : `If you may use it, DeepSeek V3 alone gets ${pct(g.single[CHINA].accuracy)} for ${usd(g.single[CHINA].per_1000, 2)}. A model that good and that cheap leaves a router little to add.`);
  });
} catch (err) { fail(err); }
