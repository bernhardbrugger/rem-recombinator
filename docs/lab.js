"use strict";
const el = (id) => document.getElementById(id);
const notes = el("notes"),
  strategy = el("strategy"),
  pairs = el("pairs");
let sample,
  limits,
  fragments,
  version = 0,
  reviewVersion = 0;

// Draw two interwoven clouds of points, independent of the experiment.
function draw() {
  const ctx = document.querySelector("canvas").getContext("2d");
  ctx.translate(600, 550);
  ctx.rotate(-0.43);
  ctx.globalCompositeOperation = "lighter";
  let seed = 119;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 165; i++) {
    const u = (i / 165) * Math.PI * 2;
    for (let j = 0; j < 320; j++) {
      const v = (j / 320) * Math.PI * 2;
      const r = 315 + 135 * Math.cos(u + 3 * v) + 42 * Math.sin(5 * v);
      const x = r * Math.cos(v),
        y =
          r * Math.sin(v) * 0.72 +
          130 * Math.sin(u + 3 * v) +
          80 * Math.sin(2 * v);
      const scatter = rand() ** 7 * 95;
      ctx.fillStyle = Math.sin(v + u * 0.15) > 0 ? "#9574ff" : "#69cdff";
      ctx.globalAlpha = 0.12 + 0.48 * rand() ** 3;
      ctx.beginPath();
      ctx.arc(
        x + scatter * (rand() - 0.5),
        y + scatter * (rand() - 0.5),
        0.7 + rand() ** 5 * 2,
        0,
        Math.PI * 2,
      );
      ctx.fill();
    }
  }
}
draw();

const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const norm = (a) => Math.sqrt(dot(a, a));
const unit = (a) => {
  const n = norm(a) || 1;
  return a.map((x) => Math.fround(x / n));
};
const cosine = (a, b) => dot(a, b) / (norm(a) * norm(b) || 1);

// Mirror DeterministicEmbedder with the public demo's 32 dimensions.
async function embed(text) {
  const vector = Array(32).fill(0);
  const words = text.toLowerCase().match(/[a-z0-9]+/g) || [];
  const encoder = new TextEncoder();
  await Promise.all(
    words.map(async (word) => {
      const bytes = new Uint8Array(
        await crypto.subtle.digest("SHA-256", encoder.encode(word)),
      );
      vector[bytes[0] % 32] += bytes[4] % 2 ? -1 : 1;
    }),
  );
  return unit(vector);
}

const opposites =
  "always never,increase decrease,increases decreases,increased decreased,confirm disconfirm,support refute,cause prevent,necessary contingent,stable unstable,positive negative,true false,central peripheral,invariant context-dependent"
    .split(",")
    .map((pair) => pair.split(" "));
const has = (f, word) => new RegExp("\\b" + word + "\\b", "i").test(f.text);
function rank(rows, mode) {
  const leaders = [];
  if (mode === 0)
    for (const a of rows) {
      let best = -1;
      for (const b of leaders) {
        const sim = cosine(a.v, b.v);
        if (sim > best) {
          best = sim;
          a.cluster = b.id;
        }
      }
      if (best < limits.cluster_link) {
        a.cluster = a.id;
        leaders.push(a);
      }
    }
  const [low, high] = [limits.bridge, limits.analogy, limits.dialectic][mode];
  const result = [];
  for (const left of rows)
    for (const right of rows) {
      if (left.id >= right.id) continue;
      let a = left,
        b = right;
      const sim = cosine(a.v, b.v);
      if (sim < low || sim > high) continue;
      let score = sim;
      if (mode === 0) {
        if (a.cluster === b.cluster) continue;
        const x = unit(a.v),
          y = unit(b.v);
        const mid = unit(x.map((val, i) => val + y[i]));
        if (!norm(mid)) continue;
        score =
          1 -
          Math.max(
            0,
            ...rows
              .filter((f) => f !== a && f !== b)
              .map((f) => cosine(mid, f.v)),
          );
      } else if (mode === 1) {
        if (
          a.domain === b.domain ||
          [a.domain, b.domain].includes("unspecified")
        )
          continue;
        if (a.domain > b.domain) [a, b] = [b, a];
      } else {
        const tension = opposites.filter(
          ([x, y]) => (has(a, x) && has(b, y)) || (has(a, y) && has(b, x)),
        ).length;
        if (!tension) continue;
        score = tension * (1 - Math.abs(sim - limits.dialectic_target));
      }
      result.push({ a, b, sim, score });
    }
  return result
    .sort((x, y) => y.score - x.score || x.a.id - y.a.id || x.b.id - y.b.id)
    .slice(0, 3);
}

function invalidate() {
  version++;
  reviewVersion++;
  el("review").hidden = true;
  pairs.textContent = "Änderungen mit „Paare berechnen“ übernehmen.";
}
function choose(button, text) {
  for (const item of pairs.children)
    item.setAttribute("aria-pressed", String(item === button));
  el("parents").textContent = text;
  el("idea").value = "";
  el("review").hidden = false;
  evaluateIdea();
}
async function run() {
  invalidate();
  const current = version,
    mode = strategy.selectedIndex;
  el("rule").textContent = [
    "Verschiedene Cluster, Kosinus 0,05–0,35. Ein ungewöhnlicher Mittelpunkt erhöht den Rang.",
    "Verschiedene Fachgebiete, Kosinus 0,15–0,55. Die größte Ähnlichkeit gewinnt.",
    "Englische Gegensatzpaare wie always und never, Kosinus 0,20–0,75. Idealwert 0,45.",
  ][mode];
  const lines = notes.value.split(/\n/).filter((s) => s.trim());
  if (
    lines.length < 2 ||
    lines.length > 30 ||
    lines.some((s) => !/^\s*[^|]*[^|\s][^|]*\|.*[a-z0-9]/i.test(s))
  ) {
    pairs.textContent =
      "Bitte 2 bis 30 Zeilen im Format „Fachgebiet | English text“ eingeben.";
    return;
  }
  pairs.textContent = "Berechne …";
  try {
    const rows = await Promise.all(
      lines.map(async (line, i) => {
        const [domain, ...parts] = line.split("|"),
          text = parts.join("|").trim();
        return {
          id: i + 1,
          domain: domain.trim().toLowerCase(),
          text,
          v: await embed(text),
        };
      }),
    );
    if (current !== version) return;
    fragments = rows;
    const results = rank(rows, mode);
    pairs.replaceChildren();
    if (!results.length) {
      pairs.textContent =
        "Kein Paar erfüllt beide Bedingungen. Ändere die Notizen oder das Verfahren.";
      if (mode === 2 && notes.value === sample) {
        const example = document.createElement("button");
        example.textContent = "Gegensatzbeispiel anhängen →";
        example.onclick = () => {
          notes.value += "\nscience | Heat never increases entropy.";
          run();
        };
        pairs.append(example);
      }
    }
    results.forEach(({ a, b, sim, score }, i) => {
      const button = document.createElement("button"),
        title = document.createElement("strong");
      title.textContent = `#${a.id} × #${b.id} · Score ${score.toFixed(3)} · cos ${sim.toFixed(3)}`;
      const text = a.text + " ↔ " + b.text;
      button.append(title, text);
      button.onclick = () => {
        choose(button, text);
        el("idea").focus();
      };
      pairs.append(button);
    });
    if (results.length)
      choose(pairs.firstChild, pairs.firstChild.lastChild.textContent);
  } catch {
    if (current === version)
      pairs.textContent =
        "Berechnung fehlgeschlagen. Öffne die Seite über HTTPS in einem aktuellen Browser.";
  }
}

async function evaluateIdea() {
  const current = ++reviewVersion,
    out = el("decision"),
    text = el("idea").value;
  if (!/[a-z0-9]/i.test(text)) {
    out.textContent = "Gib eine englische Hypothese ein.";
    return;
  }
  const v = await embed(text);
  if (current !== reviewVersion) return;
  const nearest = Math.max(...fragments.map((f) => cosine(v, f.v)));
  const scores = Array.from(
    el("axes").querySelectorAll("input"),
    (x) => Number(x.value) / 100,
  );
  const total = dot(scores, Object.values(limits.weights));
  const verdict =
    nearest > limits.novelty_ceiling
      ? "Zu ähnlich"
      : nearest < limits.incoherence_floor
        ? "Zu weit entfernt"
        : Math.min(...scores) < limits.axis_floor
          ? "Einzelwert zu niedrig"
          : total < limits.accept
            ? "Gesamtwert zu niedrig"
            : "Angenommen";
  out.textContent = `${verdict} · Kosinus ${nearest.toFixed(3)} · Gesamt ${(total * 100).toFixed(1)} %`;
}

function reset() {
  el("idea").value = "";
  for (const slider of el("axes").querySelectorAll("input")) {
    slider.value = 60;
    slider.dispatchEvent(new Event("input"));
  }
  notes.value = sample;
  strategy.selectedIndex = 0;
  run();
}
async function init() {
  const data = await (await fetch("geometry.json")).json();
  limits = data.thresholds;
  sample = data.fragments.map((f) => f.domain + " | " + f.text).join("\n");
  [
    "Neuheit",
    "Logik",
    "Widerlegbarkeit",
    "Fächerübergreifender Nutzen",
  ].forEach((name, i) => {
    const label = document.createElement("label"),
      slider = document.createElement("input"),
      value = document.createElement("span");
    slider.type = "range";
    slider.value = 60;
    const update = () => (value.textContent = slider.value + " %");
    update();
    slider.oninput = () => {
      update();
      evaluateIdea();
    };
    label.append(
      name + " (" + Object.values(limits.weights)[i] * 100 + " %) · ",
      value,
      slider,
    );
    el("axes").append(label);
  });
  el("idea").oninput = evaluateIdea;
  notes.oninput = invalidate;
  strategy.onchange = run;
  el("run").onclick = run;
  el("reset").onclick = reset;
  reset();
}
init().catch(
  () =>
    (pairs.textContent =
      "Beispieldaten konnten nicht geladen werden. Bitte neu laden."),
);
