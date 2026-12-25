// The hero's scene: a control tower and an island for each model. Every paper plane is a recorded question
// flying to the model the rule picked; an island stands as high as its price, and its ring flashes green for
// a right answer and red for a wrong one. The two coin stacks are the bill: GPT-4o for everything, and yours.
export default function airfield(s) {
  const { THREE, live, night, lite, root, tick, label, plain, at, mesh, tilt, pick, BAD, GOOD, rand } = s, phone = innerWidth < 760;
  tilt(phone ? 0.46 : 0.4);
  const names = live.models || [], r = rand || Math.random, C = (n, d) => new THREE.Color(night ? n : d);
  const probe = document.createElement('i'); document.body.append(probe);
  const tone = Object.fromEntries(names.map((m, i) => { probe.style.color = `var(--m${i + 1})`; return [m, new THREE.Color(getComputedStyle(probe).color)]; }));
  probe.remove();
  const sea = C('#101a33', '#d8e2f6'), stone = C('#4a61a3', '#a9bce0'), white = C('#f4f8ff', '#ffffff'), gold = C('#ffc56b', '#d99a2b'), good = GOOD.clone(), bad = BAD.clone();
  const solid = (c, e = 0.15, o = {}) => ({ color: c, emissive: c, emissiveIntensity: e, roughness: 0.55, metalness: 0.05, ...o });
  const water = plain(at(mesh(new THREE.CylinderGeometry(6.4, 6.7, 0.18, 72), sea, solid(sea, 0.12)), 0, -0.1, 0)); water.userData.loose = true; root.add(water);
  for (const q of [2.4, 4.1, 5.8]) { const g = plain(at(mesh(new THREE.TorusGeometry(q, 0.012, 6, 96), stone, solid(stone, 0.5)), 0, 0.01, 0)); g.rotation.x = Math.PI / 2; g.userData.loose = true; root.add(g); }
  const room = plain(at(mesh(new THREE.BoxGeometry(10.2, 3.9, 5.2), sea), 0, 1.9, 0)); room.material.visible = false; root.add(room);
  // the tower
  const T = new THREE.Vector3(0, 0, 2.6), tower = new THREE.Group();
  tower.add(plain(at(mesh(new THREE.CylinderGeometry(0.16, 0.3, 1.5, 20), stone, solid(stone, 0.2)), 0, 0.75, 0)), plain(at(mesh(new THREE.CylinderGeometry(0.52, 0.34, 0.42, 8), white, solid(white, night ? 0.35 : 0.05)), 0, 1.66, 0)), plain(at(mesh(new THREE.ConeGeometry(0.4, 0.2, 8), tone['gpt-4o'], solid(tone['gpt-4o'], 0.4)), 0, 1.97, 0)));
  const dish = plain(at(mesh(new THREE.TorusGeometry(0.62, 0.02, 8, 48), gold, solid(gold, 0.8)), 0, 1.66, 0)); dish.rotation.x = Math.PI / 2; tower.add(dish);
  tower.position.copy(T); root.add(tower);
  label('autopilot', [T.x, 0, T.z + 0.5], { dy: 14, cls: 'big' });
  // the islands, cheapest on the left
  const per = (m) => live.price[m][0] * 1 + live.price[m][1] * 0.2, SHORT = { 'gemini-1.5-flash': 'Gemini Flash', 'llama-3.1-8b': 'Llama 8B', 'gpt-4o-mini': 'GPT-4o mini', 'deepseek-v3': 'DeepSeek V3', 'llama-3.1-70b': 'Llama 70B', 'gpt-4o': 'GPT-4o' };
  const isles = Object.fromEntries(names.map((m, i) => {
    const a = Math.PI * (1.02 + (0.96 * i) / (names.length - 1)), R = 4.9, h = 0.3 + 1.2 * Math.sqrt(per(m)), g = new THREE.Group(), rock = plain(at(mesh(new THREE.CylinderGeometry(0.72, 0.98, h, lite ? 7 : 9), stone, solid(stone, night ? 0.3 : 0.06, { flatShading: true })), 0, h / 2, 0)), pad = plain(at(mesh(new THREE.CylinderGeometry(0.8, 0.74, 0.12, 44), tone[m], solid(tone[m], night ? 0.45 : 0.12)), 0, h + 0.05, 0)), ring = plain(at(mesh(new THREE.TorusGeometry(0.98, 0.045, 8, 56), tone[m], solid(tone[m], 0.6)), 0, h + 0.1, 0));
    ring.rotation.x = Math.PI / 2;
    g.add(rock, pad, ring); g.position.set(Math.cos(a) * R, 0, Math.sin(a) * R * 0.66 + 0.5);
    root.add(g);
    const o = { g, h, ring, pad, flash: 0, ok: true, n: 0, tag: label(SHORT[m], [g.position.x, h + 0.35, g.position.z], { dy: phone ? -10 : -16, shy: phone }), top: new THREE.Vector3(g.position.x, h + 0.16, g.position.z) };
    pick(rock, () => { const b = document.querySelector(`#crew [data-m="${m}"]`); b?.closest('section').scrollIntoView(); });
    return [m, o];
  }));
  // the bill, in coins
  const coin = new THREE.CylinderGeometry(0.36, 0.36, 0.07, lite ? 20 : 36), M = new THREE.Matrix4(), MAX = 34, pile = (x, c) => {
    const p = plain(new THREE.InstancedMesh(coin, new THREE.MeshStandardMaterial({ ...solid(c, night ? 0.25 : 0.05), roughness: 0.35, metalness: 0.35 }), MAX)), top = new THREE.Object3D();
    p.frustumCulled = false; p.castShadow = true; p.count = 0; top.position.set(x, 0.2, 2.5); root.add(p, top);
    return { p, x, h: 0, top };
  };
  const whole = pile(3.55, tone['gpt-4o']), mine = pile(2.55, gold);
  whole.tag = label('', whole.top, { dy: -14, cls: '' }); mine.tag = label('', mine.top, { dy: -14, cls: '' });
  // the planes
  const N = lite ? 18 : 34, paper = new THREE.BufferGeometry();
  paper.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0.42, -0.24, 0.05, -0.3, -0.03, 0, -0.3, 0, 0, 0.42, 0.03, 0, -0.3, 0.24, 0.05, -0.3, 0, 0, 0.42, -0.03, 0, -0.3, 0, -0.13, -0.3, 0, 0, 0.42, 0, -0.13, -0.3, 0.03, 0, -0.3]), 3));
  paper.computeVertexNormals();
  const planes = plain(new THREE.InstancedMesh(paper, new THREE.MeshStandardMaterial({ color: white, emissive: white, emissiveIntensity: night ? 0.55 : 0.1, side: THREE.DoubleSide, flatShading: true }), N)), sky = [], P = new THREE.Vector3(), Q = new THREE.Vector3(), B = new THREE.Vector3(), O = new THREE.Object3D(), zero = new THREE.Matrix4().makeScale(0, 0, 0);
  planes.frustumCulled = false; planes.userData.loose = true; root.add(planes);
  for (let i = 0; i < N; i++) planes.setMatrixAt(i, zero);
  const path = (f, u, v) => { const a = (1 - u) * (1 - u), b = 2 * u * (1 - u), c = u * u; return v.set(a * f.a.x + b * f.b.x + c * f.c.x, a * f.a.y + b * f.b.y + c * f.c.y, a * f.a.z + b * f.b.z + c * f.c.z); };
  tick.push((t, dt) => {
    for (const [m, ok] of live.flights?.splice(0) || []) { const o = isles[m]; if (o && sky.length < N) sky.push({ o, ok, u: 0, a: new THREE.Vector3(T.x, 1.75, T.z), c: o.top, b: new THREE.Vector3((T.x + o.top.x) / 2 + (r() - 0.5) * 1.6, 3.9 + r() * 0.8, (T.z + o.top.z) / 2 + 0.4) }); }
    for (let i = 0; i < N; i++) planes.setMatrixAt(i, zero);
    for (let i = sky.length - 1; i >= 0; i--) {
      const f = sky[i];
      f.u += dt * 0.62;
      if (f.u >= 1) { f.o.flash = 1; f.o.ok = f.ok; sky.splice(i, 1); continue; }
      path(f, f.u, P); path(f, Math.min(1, f.u + 0.03), Q);
      O.position.copy(P); O.up.set(0, 1, 0); O.lookAt(Q); O.rotateZ(Math.sin(f.u * 5 + f.b.x) * 0.45); O.scale.setScalar(phone ? 1.5 : 1.35); O.updateMatrix();
      planes.setMatrixAt(i, O.matrix);
    }
    planes.instanceMatrix.needsUpdate = true;
    for (const m of names) { const o = isles[m]; o.flash *= Math.exp(-dt * 2.4); o.ring.material.color.copy(tone[m]).lerp(o.ok ? good : bad, Math.min(1, o.flash * 1.6)); o.ring.material.emissive.copy(o.ring.material.color); o.ring.scale.setScalar(1 + o.flash * 0.35); }
    dish.rotation.z = t * 1.2; dish.position.y = 1.66 + Math.sin(t * 1.6) * 0.05;
    const b = live.stacks, k = 1 - Math.exp(-dt * 5);
    for (const [w, v] of [[whole, b?.big], [mine, b?.spent]]) {
      w.h += ((b ? v / b.full : 0) * MAX - w.h) * k;
      w.p.count = Math.min(MAX, Math.ceil(w.h));
      for (let j = 0; j < w.p.count; j++) w.p.setMatrixAt(j, M.makeTranslation(w.x + Math.sin(j * 2.3) * 0.018, 0.05 + j * 0.076, 2.5 + Math.cos(j * 1.7) * 0.018));
      w.p.instanceMatrix.needsUpdate = true;
      w.top.position.y = 0.15 + w.p.count * 0.076; w.tag.text = v ? `$${v.toFixed(2)}` : '';
      w.tag.on = !!v;
    }
  });
}
