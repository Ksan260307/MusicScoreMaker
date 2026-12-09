/* Music Score Maker — AI composition (✨ AI 作曲): the composer form, the stage stepper of a running
 * composition, and the composer's notes of a finished one (song map, motif, self-review scorecard).
 *
 * Uses the helpers of app.js ($, h, fill, api, show, toast, openDialog, state, claudeAccess, claudeCost ...),
 * which is loaded first; app.js calls setupCompose(), showCompose(), renderComposeSteps() and
 * renderCompositionInfo().
 */
"use strict";

const COMPOSE_STAGES = [
  { id: "plan", label: "構想", sub: "イメージ・構成・モチーフ" },
  { id: "write", label: "作曲", sub: "全パートの全小節" },
  { id: "check", label: "点検", sub: "和声・終止・音域・モチーフ…" },
  { id: "revise", label: "推敲", sub: "点検結果をもとに磨く" },
];
const DYN_LEVEL = { pp: 0, p: 1, mp: 2, mf: 3, f: 4, ff: 5 };
const KEYS = ["C", "G", "D", "A", "E", "B", "F", "Bb", "Eb", "Ab", "Db", "F#",
  "Am", "Em", "Bm", "F#m", "C#m", "Dm", "Gm", "Cm", "Fm"];
const MEASURE_CHOICES = [8, 12, 16, 24, 32, 48, 64];
const CHECK_MARKS = { good: "◎", ok: "○", warn: "△" };
const IDEAS = [
  { label: "雨上がりの朝の歌", theme: "雨上がりの朝、窓から差しこむ光。少し切ないけれど前向きになれる曲", genre: "jpop",
    ensemble: "song_piano", lyrics: "write" },
  { label: "夏の終わりのボサノバ", theme: "夏の終わりの夕暮れ、海辺のカフェ。けだるくて少し懐かしい", genre: "bossa",
    ensemble: "song_guitar", lyrics: "none" },
  { label: "冒険のはじまり", theme: "小さな村から旅立つ朝。わくわくする冒険のはじまりのテーマ", genre: "game",
    ensemble: "strings", lyrics: "none" },
  { label: "眠る前のピアノ", theme: "一日の終わり、明かりを落とした部屋で聴く静かなピアノ曲", genre: "ballad",
    ensemble: "piano_solo", lyrics: "none" },
  { label: "雪の日のワルツ", theme: "雪の降る街を窓から眺める、あたたかくて少し切ないワルツ", genre: "waltz",
    ensemble: "strings", lyrics: "none" },
  { label: "放課後のロック", theme: "放課後、自転車で坂道を駆け下りる。まっすぐで爽快な青春の歌", genre: "rock",
    ensemble: "band", lyrics: "write" },
  { label: "深夜のローファイ", theme: "深夜の作業部屋、コーヒーと窓の雨音。ゆるく落ち着くループ", genre: "lofi",
    ensemble: "piano_trio", lyrics: "none" },
  { label: "森のかくれんぼ", theme: "どうぶつたちが森でかくれんぼをする、楽しくて元気なこどものうた", genre: "children",
    ensemble: "song_piano", lyrics: "write" },
  { label: "雨の夜のジャズ", theme: "雨の夜のジャズクラブ。ほろ苦くて、少しおしゃれ", genre: "jazz",
    ensemble: "sax_quartet", lyrics: "none" },
  { label: "旅の終わりのエンドロール", theme: "長い旅の終わり。静かに始まり、大きく感動的に盛り上がる", genre: "cinematic",
    ensemble: "strings", lyrics: "none" },
  { label: "春風のフルート", theme: "春の野原を吹きぬける風と、ひらひら舞う蝶", genre: "classical",
    ensemble: "flute_piano", lyrics: "none" },
  { label: "週末のダンス", theme: "金曜の夜、街の灯りの中で踊りだしたくなる曲", genre: "dance",
    ensemble: "piano_trio", lyrics: "none" },
];

const compose = {
  genre: "",          // GENRES id ("" = おまかせ)
  ensemble: "",       // ENSEMBLES id, "" = おまかせ, "custom" = the instrument chips
  lyrics: "none",
  inspiredBy: null,   // {id, title} of an analysis job
  mapTimer: 0,        // animation frame of the song map's playhead
  idea: -1,
};

// ---------------------------------------------------------------------------------------- the form
function radioChips(box, items, current, onpick) {
  box.replaceChildren(...items.map((it) => {
    const chip = h("button", { type: "button", class: `chip${it.id === current ? " on" : ""}`, role: "radio",
      "aria-checked": String(it.id === current), title: it.title || null, "data-id": it.id }, it.label);
    chip.addEventListener("click", () => {
      for (const c of box.children) {
        c.classList.toggle("on", c === chip);
        c.setAttribute("aria-checked", String(c === chip));
      }
      onpick(it.id);
    });
    return chip;
  }));
}

function setupCompose() {
  const info = state.info.compose;
  if (!info) return;
  const c = state.info.claude;
  $("#cp-model").textContent = c.model;
  radioChips($("#cp-genres"), [{ id: "", label: "おまかせ" },
    ...info.genres.map((g) => ({ id: g.id, label: g.label, title: g.text }))], "", (id) => {
    compose.genre = id;
    if (id) $("#cp-genre-free").value = "";
  });
  $("#cp-genre-free").addEventListener("input", () => {
    if ($("#cp-genre-free").value.trim() && compose.genre) {
      compose.genre = "";
      for (const ch of $("#cp-genres").children) ch.classList.toggle("on", ch.dataset.id === "");
    }
  });
  radioChips($("#cp-ensembles"), [{ id: "", label: "おまかせ" },
    ...info.ensembles.map((e) => ({ id: e.id, label: e.label })), { id: "custom", label: "楽器を選ぶ…" }], "", (id) => {
    compose.ensemble = id;
    show("#cp-instruments", id === "custom");
  });
  const chips = $("#cp-instruments");
  for (const inst of state.info.instruments) {
    const cb = h("input", { type: "checkbox", value: inst.id });
    const chip = h("label", { class: "chip" }, cb, inst.name);
    cb.addEventListener("change", () => chip.classList.toggle("on", cb.checked));
    chips.append(chip);
  }
  radioChips($("#cp-lyrics-mode"), Object.entries(info.lyrics_modes).map(([id, label]) => ({ id, label })), "none",
    (id) => { compose.lyrics = id; show("#cp-lyrics", id === "given"); });

  const meas = $("#cp-measures");
  for (const m of MEASURE_CHOICES) {
    meas.append(h("option", { value: m, selected: m === info.measures.default }, `${m} 小節${m === 32 ? "（約 1 分半）" : ""}`));
  }
  const key = $("#cp-key");
  key.append(h("option", { value: "" }, "おまかせ"));
  for (const k of KEYS) key.append(h("option", { value: k }, k.endsWith("m") ? `${k.slice(0, -1)} マイナー（${k}）` : `${k} メジャー`));
  const ts = $("#cp-ts");
  ts.append(h("option", { value: "" }, "おまかせ"));
  for (const t of info.time_signatures) ts.append(h("option", { value: t }, t));
  const diff = $("#cp-difficulty");
  for (const k of [1, 2, 3, 4, 5]) diff.append(h("option", { value: k, selected: k === 3 }, `${k} ${diffLabel(k)}`));
  const rev = $("#cp-revisions");
  for (let k = 0; k <= info.max_revisions; k++) {
    rev.append(h("option", { value: k, selected: k === 1 }, k === 0 ? "しない" : `${k} 回${k === 1 ? "（標準）" : ""}`));
  }
  const ta = $("#cp-theme");
  ta.addEventListener("input", () => { $("#cp-theme-count").textContent = `${ta.value.length} / 2000`; });
  $("#btn-dice").addEventListener("click", () => applyIdea(nextIdea()));
  $("#btn-cp-prompt").addEventListener("click", showComposePrompt);
  $("#btn-compose-go").addEventListener("click", startComposition);
  $("#btn-compose").addEventListener("click", () => { compose.inspiredBy = null; location.hash = "#/compose"; });
  $("#btn-cta-compose").addEventListener("click", () => { compose.inspiredBy = null; location.hash = "#/compose"; });
  $("#btn-inspire").addEventListener("click", () => {
    if (!state.job) return;
    compose.inspiredBy = { id: state.job.id, title: state.job.title };
    location.hash = "#/compose";
  });

  const acc = claudeAccess(c);
  const status = $("#cp-status");
  status.textContent = acc.text;
  status.classList.toggle("ok", acc.ok);
  show(status);
  $("#btn-compose-go").disabled = !acc.ok;
  $("#cp-cost").textContent = claudeCost(c);
  renderComposeCta();
}

function nextIdea() {
  let i = Math.floor(Math.random() * IDEAS.length);
  if (i === compose.idea) i = (i + 1) % IDEAS.length;
  compose.idea = i;
  return IDEAS[i];
}

function pickChip(box, id) {
  const chip = Array.from(box.children).find((c) => c.dataset.id === id);
  if (chip) chip.click();
}

function applyIdea(idea) {
  $("#cp-theme").value = idea.theme;
  $("#cp-theme").dispatchEvent(new Event("input"));
  $("#cp-genre-free").value = "";
  pickChip($("#cp-genres"), idea.genre || "");
  pickChip($("#cp-ensembles"), idea.ensemble || "");
  pickChip($("#cp-lyrics-mode"), idea.lyrics || "none");
}

/** The invitation on the home screen, with a few ideas to start from. */
function renderComposeCta() {
  const box = $("#cta-ideas");
  if (!box) return;
  const picks = IDEAS.slice().sort(() => Math.random() - 0.5).slice(0, 4);
  box.replaceChildren(...picks.map((idea) => h("button", { type: "button", class: "chip idea",
    onclick: () => { compose.inspiredBy = null; location.hash = "#/compose"; setTimeout(() => applyIdea(idea), 0); } },
  `💡 ${idea.label}`)));
}

function showCompose() {
  state.pollToken++;
  state.job = null;
  hideJobCards();
  show("#sec-input", false);
  show("#sec-compose-cta", false);
  show("#sec-compose");
  const insp = $("#cp-inspire");
  if (compose.inspiredBy) {
    fill(insp, h("span", {}, "🎧 「", h("strong", {}, compose.inspiredBy.title), "」の雰囲気（テンポ感・リズム・響き・編成）を参考に、"
      + "メロディは新しく作ります。"),
    h("button", { type: "button", class: "ghost icon", "aria-label": "参考にしない", title: "参考にしない",
      onclick: () => { compose.inspiredBy = null; show(insp, false); } }, "×"));
    show(insp);
  } else {
    show(insp, false);
  }
  $("#compose-error").textContent = "";
  document.title = "AI 作曲 - Music Score Maker";
  window.scrollTo({ top: 0 });
}

function composeBody() {
  const tempo = $("#cp-tempo").value.trim();
  const ensemble = compose.ensemble === "custom" ? "" : compose.ensemble;
  return {
    theme: $("#cp-theme").value.trim(),
    genre: compose.genre || $("#cp-genre-free").value.trim(),
    ensemble,
    instruments: compose.ensemble === "custom" ? $$("#cp-instruments input:checked").map((x) => x.value) : [],
    measures: Number($("#cp-measures").value),
    key: $("#cp-key").value,
    tempo: tempo ? Number(tempo) : null,
    time_signature: $("#cp-ts").value,
    difficulty: Number($("#cp-difficulty").value),
    lyrics_mode: compose.lyrics,
    lyrics: compose.lyrics === "given" ? $("#cp-lyrics").value : "",
    motif: $("#cp-motif").value.trim(),
    effort: $("#cp-effort").value,
    revisions: Number($("#cp-revisions").value),
    inspired_by: compose.inspiredBy ? compose.inspiredBy.id : null,
  };
}

async function showComposePrompt() {
  const err = $("#compose-error");
  err.textContent = "";
  try {
    const p = await api("/api/compose/prompt", { method: "POST", body: composeBody() });
    await openDialog("Claude に送信する内容（プレビュー）", [
      h("p", { class: "hint" }, `これはプレビューです。Claude は呼び出していません。最初の依頼は合計 ${fmtInt(p.system.length + p.user.length)} 文字`
        + "（作曲のルールはキャッシュされ、続く作曲・推敲の依頼では安くなります）。"),
      h("h3", {}, "作曲の依頼"), h("pre", { class: "prompt" }, p.user),
      h("details", {}, h("summary", {}, "システムプロンプト（作曲のルールと楽譜データの書き方）"), h("pre", { class: "prompt" }, p.system)),
    ], [{ label: "閉じる", value: "close", primary: true }]);
  } catch (e) {
    err.textContent = e.message;
  }
}

async function startComposition() {
  const err = $("#compose-error");
  err.textContent = "";
  const body = composeBody();
  if (body.lyrics_mode === "given" && !body.lyrics.trim()) {
    err.textContent = "曲を付ける歌詞を入力してください";
    return;
  }
  if (await requestComposition(body, "作曲する")) return;
}

/** Confirm and start a composition job (a new piece, or a variation with body.plan_from). */
async function requestComposition(body, verb) {
  const c = state.info.claude;
  const calls = body.plan_from ? 1 + (body.revisions ?? 1) : 2 + (body.revisions ?? 1);
  const ok = await openDialog(c.backend === "api" ? "Claude API を呼び出します" : "Claude を呼び出します", [
    h("p", {}, `モデル ${c.model}（考える深さ: ${body.effort || "high"}）が${body.plan_from ? "同じ構想で別案を" : "構想から"}作曲します。${claudeCost(c)}。`),
    h("p", { class: "hint" }, `${body.plan_from ? "作曲" : "構想・作曲"}${body.revisions ? "・推敲" : ""}で、通常 ${calls} 回呼び出します`
      + "（楽譜データに誤りがあった場合は修正のため 1 回まで追加）。1 曲に数分かかることがあります。"),
    h("p", { class: "hint" }, "送信するのはこの画面の内容だけです" + (body.inspired_by ? "（参考にする曲は、テンポ・リズム・響きなどの特徴だけを送り、音符や音声は送りません）" : "") + "。"),
  ], [{ label: "キャンセル", value: false }, { label: verb, value: true, primary: true }]);
  if (!ok) return false;
  try {
    const job = await api("/api/compose", { method: "POST", body });
    location.hash = `#/job/${job.id}`;
    window.scrollTo({ top: 0, behavior: "smooth" });
    return true;
  } catch (e) {
    const err = $("#compose-error");
    if (err && !$("#sec-compose").classList.contains("hidden")) err.textContent = e.message;
    else toast(e.message);
    return false;
  }
}

// ---------------------------------------------------------------------------------------- progress
/** The stage stepper of a running (or failed) composition job. */
function renderComposeSteps(job) {
  const box = $("#prog-steps");
  if (!box) return;
  if (job.kind !== "composition") { show(box, false); return; }
  const at = COMPOSE_STAGES.findIndex((s) => s.id === job.stage);
  const finished = job.stage === "done";
  fill(box, COMPOSE_STAGES.map((s, i) => {
    const cls = finished || i < at ? "done" : i === at ? (job.status === "error" ? "failed" : "now") : "";
    return h("li", { class: cls }, h("b", {}, s.label), h("span", {}, s.sub));
  }));
  show(box);
}

// ---------------------------------------------------------------------------------------- result
function renderCompositionInfo(job) {
  const sec = $("#sec-arrinfo");
  const comp = job.composition;
  const arr = job.arrangement || {};
  const plan = comp.plan || {};
  const req = comp.request || {};
  const crit = comp.critique;
  const a = job.analysis;
  const facts = [
    a.key.japanese, a.time_signature, `♩ = ${a.tempo}`, `${a.measures} 小節（${fmtTime(a.duration)}）`,
    req.genre_label && req.genre_label !== "おまかせ" ? req.genre_label : null,
    req.ensemble_label || null,
    req.lyrics_mode === "write" ? "作詞も Claude" : req.lyrics_mode === "given" ? "歌詞に作曲" : null,
  ].filter(Boolean);
  const variation = h("button", { type: "button", class: "ghost", title: "同じ構想（構成・コード・モチーフ）で、メロディと伴奏を新しく書き直します",
    onclick: () => requestComposition({ plan_from: job.id, effort: req.effort || "high", revisions: 1 }, "別案を作る") }, "🎲 同じ構想で別案");
  const redo = h("button", { type: "button", class: "ghost", title: "この曲の依頼内容をフォームに入れて、作曲画面を開きます",
    onclick: () => { prefillCompose(req); location.hash = "#/compose"; } }, "✎ 条件を変えて作り直す");
  const parentBtn = job.parent ? h("button", { type: "button", class: "ghost",
    onclick: () => { location.hash = `#/job/${job.parent}`; } }, comp.inspiration ? "参考にした曲を開く" : "前の案を開く") : null;
  const u = arr.usage || {};
  const usage = [];
  if (u.input_tokens != null) {  // all input, cached or not (with a login most of it is cache reads and writes)
    const total = u.input_tokens + (u.cache_read_input_tokens || 0) + (u.cache_creation_input_tokens || 0);
    usage.push(`入力 ${fmtInt(total)}` + (u.cache_read_input_tokens
      ? `（うちキャッシュ読み込み ${fmtInt(u.cache_read_input_tokens)}）` : ""));
  }
  if (u.output_tokens != null) usage.push(`出力 ${fmtInt(u.output_tokens)}`);

  fill(sec,
    h("div", { class: "card-head" },
      h("div", {}, h("div", { class: "kicker" }, "✨ AI 作曲" + (arr.model ? ` · ${arr.model}` : "")),
        h("h2", { class: "comp-title" }, arr.title || plan.title || "オリジナル曲")),
      h("div", { class: "downloads" }, variation, redo, parentBtn,
        h("a", { href: `/api/jobs/${job.id}/arrangement.json`, download: "" }, "作曲データ JSON"))),
    h("div", { class: "chips comp-facts" }, facts.map((f) => h("span", { class: "chip" }, f))),
    comp.inspiration ? h("p", { class: "hint" }, `🎧 「${comp.inspiration}」の雰囲気を参考に作曲しました（メロディ・歌詞はオリジナル）。`) : null,
    arr.summary ? h("p", { class: "summary-text" }, arr.summary) : null,
    plan.concept ? h("blockquote", { class: "concept" }, plan.concept) : null,
    songMap(job),
    h("div", { class: "comp-grid" },
      h("div", {}, motifBox(plan), partsBox(plan)),
      crit ? scorecard(crit, comp) : null),
    lyricsBox(comp),
    arr.warnings && arr.warnings.length
      ? h("details", { class: "comp-warnings" }, h("summary", {}, `楽譜データの調整 ${arr.warnings.length} 件`),
        h("ul", { class: "warnings" }, arr.warnings.map((w) => h("li", {}, w)))) : null,
    h("div", { class: "usage" }, [
      usage.length ? `トークン: ${usage.join(" / ")}` : null,
      arr.attempts ? `Claude の呼び出し ${arr.attempts} 回` : null,
    ].filter(Boolean).join("　")));
  show(sec);
  startMapPlayhead();
}

function prefillCompose(req) {
  $("#cp-theme").value = req.theme || "";
  $("#cp-theme").dispatchEvent(new Event("input"));
  const known = Array.from($("#cp-genres").children).some((c) => c.dataset.id === req.genre);
  pickChip($("#cp-genres"), known ? req.genre : "");
  $("#cp-genre-free").value = known ? "" : (req.genre || "");
  const custom = !req.ensemble && (req.instruments || []).length;
  pickChip($("#cp-ensembles"), custom ? "custom" : (req.ensemble || ""));
  for (const cb of $$("#cp-instruments input")) {
    cb.checked = (req.instruments || []).includes(cb.value);
    cb.dispatchEvent(new Event("change"));
  }
  pickChip($("#cp-lyrics-mode"), req.lyrics_mode || "none");
  $("#cp-lyrics").value = req.lyrics || "";
  if (MEASURE_CHOICES.includes(req.measures)) $("#cp-measures").value = String(req.measures);
  $("#cp-key").value = req.key || "";
  $("#cp-ts").value = req.time_signature || "";
  $("#cp-tempo").value = req.tempo || "";
  $("#cp-difficulty").value = String(req.difficulty || 3);
  $("#cp-motif").value = req.motif || "";
  compose.inspiredBy = null;
}

/** The form of the piece: one block per section (width = bars, colour = dynamic), click to play from there. */
function songMap(job) {
  const comp = job.composition;
  const total = Math.max(1, job.analysis.measures);
  const planSecs = (comp.plan && comp.plan.sections) || [];
  let sections = (comp.sections || []).map((s) => ({ bar: s.bar, name: s.name, dynamic: s.dynamic }));
  if (!sections.length && planSecs.length) {  // no marks in the score: the plan's form
    let bar = 1;
    sections = planSecs.map((s) => { const out = { bar, name: s.name, dynamic: s.dynamic }; bar += s.bars; return out; });
  }
  if (!sections.length) return null;
  let dyn = "mf";
  const used = new Set();
  const blocks = sections.map((s, i) => {
    const end = i + 1 < sections.length ? sections[i + 1].bar : total + 1;
    dyn = s.dynamic || dyn;
    const pi = planSecs.findIndex((p, k) => !used.has(k) && p.name === s.name);
    if (pi >= 0) used.add(pi);
    return { ...s, end, dynamic: dyn, plan: pi >= 0 ? planSecs[pi] : null };
  });
  // the dynamics as terraces over the map
  const W = total;
  const y = (d) => 30 - (DYN_LEVEL[d] ?? 3) * 5;
  let path = `M0 34 L0 ${y(blocks[0].dynamic)}`;
  for (const b of blocks) path += ` L${b.bar - 1} ${y(b.dynamic)} L${b.end - 1} ${y(b.dynamic)}`;
  path += ` L${W} 34 Z`;
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} 34`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("class", "sm-curve");
  svg.setAttribute("aria-hidden", "true");
  const area = document.createElementNS(svgNS, "path");
  area.setAttribute("d", path);
  svg.append(area);

  const map = h("div", { class: "songmap", role: "list" }, blocks.map((b) => {
    const bars = b.end - b.bar;
    return h("button", { type: "button", role: "listitem", class: `sm-sec dyn-${DYN_LEVEL[b.dynamic] ?? 3}`,
      style: `flex: ${bars} 1 0`, "data-bar": b.bar,
      title: `${b.name || "—"}：小節 ${b.bar}〜${b.end - 1}（${b.dynamic}）${b.plan && b.plan.idea ? `\n${b.plan.idea}` : ""}\nクリックでここから再生`,
      onclick: () => playFromBar(b.bar, job) },
    h("span", { class: "sm-name" }, b.name || "—"),
    h("span", { class: "sm-meta" }, `${bars} 小節 · ${b.dynamic}`),
    b.plan && b.plan.chords ? h("span", { class: "sm-chords" }, b.plan.chords) : null);
  }), h("div", { class: "sm-playhead hidden", id: "sm-playhead" }));
  return h("div", { class: "songmap-box" },
    h("div", { class: "sm-head" }, h("h3", {}, "曲の地図"),
      h("span", { class: "hint" }, "セクションをクリックすると、そこから再生します。上の帯は強弱（盛り上がり）です。")),
    svg, map);
}

function playFromBar(bar, job) {
  const sp = state.scorePlayer;
  const spb = job.composition.seconds_per_bar;
  if (!sp || !sp.player || !spb || !sp.player.duration) {
    toast("楽譜の準備ができると、ここから再生できます");
    return;
  }
  sp.player.seek((bar - 1) * spb);
  if (!sp.player.playing) sp.player.play();
  const player = $("#score-player");
  if (player) player.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/** Moves the song map's playhead while the score plays. */
function startMapPlayhead() {
  cancelAnimationFrame(compose.mapTimer);
  const tick = () => {
    const head = $("#sm-playhead");
    const job = state.job;
    if (!head || !job || !job.composition) return;
    const sp = state.scorePlayer;
    const p = sp && sp.player;
    const spb = job.composition.seconds_per_bar;
    const total = Math.max(1, job.analysis.measures);
    if (p && spb && p.duration && (p.playing || p.position() > 0)) {
      const frac = Math.min(1, p.position() / (spb * total));
      head.style.left = `${(frac * 100).toFixed(2)}%`;
      show(head);
      const bar = Math.floor(p.position() / spb) + 1;
      for (const el of $$(".sm-sec")) {
        const from = Number(el.dataset.bar);
        const next = el.nextElementSibling && el.nextElementSibling.dataset.bar ? Number(el.nextElementSibling.dataset.bar) : total + 1;
        el.classList.toggle("playing", p.playing && bar >= from && bar < next);
      }
    } else {
      show(head, false);
    }
    compose.mapTimer = requestAnimationFrame(tick);
  };
  compose.mapTimer = requestAnimationFrame(tick);
}

function motifBox(plan) {
  const bars = (plan.motif && plan.motif.bars) || [];
  if (!bars.length) return null;
  const notes = [];
  bars.slice(0, 2).forEach((text, b) => {
    for (const tok of String(text).trim().split(/\s+/)) {
      const parts = tok.split(":");
      if (parts.length < 3) continue;
      const start = quarters(parts[0]);
      const len = quarters(parts[2]);
      for (const name of parts[1].split("+")) {
        const p = midiOf(name);
        if (p != null && start != null && len) notes.push({ start: b * 4 + start, len, pitch: p });
      }
    }
  });
  if (!notes.length) return null;
  const lo = Math.min(...notes.map((n) => n.pitch)) - 1;
  const hi = Math.max(...notes.map((n) => n.pitch)) + 1;
  const end = Math.max(...notes.map((n) => n.start + n.len), 4);
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${end * 20} ${(hi - lo + 1) * 6}`);
  svg.setAttribute("class", "motif-roll");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "モチーフのピアノロール");
  for (const n of notes) {
    const r = document.createElementNS(svgNS, "rect");
    r.setAttribute("x", n.start * 20 + 1);
    r.setAttribute("y", (hi - n.pitch) * 6);
    r.setAttribute("width", Math.max(2, n.len * 20 - 2));
    r.setAttribute("height", 5);
    r.setAttribute("rx", 1.5);
    svg.append(r);
  }
  return h("div", { class: "comp-box" }, h("h3", {}, "モチーフ（曲の核になる動機）"), svg,
    plan.motif.description ? h("p", { class: "hint" }, plan.motif.description) : null);
}

function quarters(text) {
  const m = String(text).match(/^(?:(\d+)\+)?(\d+(?:\.\d+)?|\.\d+)(?:\/(\d+))?$/);
  if (!m) return null;
  let v = Number(m[2]);
  if (m[3]) v /= Number(m[3]);
  if (m[1]) v += Number(m[1]);
  return v;
}

function midiOf(name) {
  const m = String(name).match(/^([A-Ga-g])([#b♯♭]*)(-?\d)$/);
  if (!m) return null;
  const base = { c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11 }[m[1].toLowerCase()];
  let acc = 0;
  for (const ch of m[2]) acc += ch === "#" || ch === "♯" ? 1 : -1;
  return (Number(m[3]) + 1) * 12 + base + acc;
}

function partsBox(plan) {
  const parts = plan.parts || [];
  if (!parts.length) return null;
  return h("div", { class: "comp-box" }, h("h3", {}, "編成と役割"),
    h("ul", { class: "comp-parts" }, parts.map((p) => h("li", {},
      h("strong", {}, p.name || (instById(p.instrument) || { name: p.instrument }).name),
      h("span", { class: "badge gray" }, (instById(p.instrument) || { name: p.instrument }).name),
      p.idea ? h("span", { class: "muted" }, ` ${p.idea}`) : null))),
    plan.style ? h("p", { class: "hint" }, plan.style) : null);
}

/** The lyrics as sung under the notes (Claude may have changed the plan's draft while setting them). */
function lyricsBox(comp) {
  const sung = (comp.sung_lyrics || []).filter((l) => l.text && l.text.trim());
  const lyr = sung.length ? sung : ((comp.plan && comp.plan.lyrics) || []).filter((l) => l.text && l.text.trim());
  if (!lyr.length) return null;
  return h("details", { class: "comp-box lyrics-box", open: true }, h("summary", {}, "歌詞"),
    h("div", { class: "lyrics" }, lyr.map((l) => h("div", { class: "lyric-sec" },
      h("span", { class: "badge gray" }, l.section || "—"), h("p", {}, l.text)))));
}

/** The self-review: the checks of the version kept, and the score of every version. */
function scorecard(crit, comp) {
  const history = comp.history || [];
  const pct = Math.max(0, Math.min(100, crit.score));
  const ring = h("div", { class: "score-ring", style: `--p:${pct}`, role: "img", "aria-label": `点検の総合点 ${pct} 点` },
    h("strong", {}, String(pct)), h("span", {}, crit.grade || ""));
  const versions = history.length > 1 ? h("ol", { class: "versions" }, history.map((v, i) => h("li", {
    class: i === comp.chosen ? "chosen" : "", title: v.notes || "" },
  h("span", { class: "v-name" }, v.stage === "draft" ? "初稿" : `推敲 ${i}`),
  h("span", { class: "v-score" }, v.score != null ? `${v.score} 点` : "—"),
  i === comp.chosen ? h("span", { class: "badge ok" }, "採用") : null)))
    : history.length === 1 && comp.revisions ? h("p", { class: "hint" }, "初稿に直すべき点がなかったため、推敲はしませんでした。")
      : null;
  const checks = h("ul", { class: "checks" }, (crit.checks || []).map((c) => {
    const row = h("li", { class: `check-${c.status}` },
      h("span", { class: "mark", "aria-label": c.status }, CHECK_MARKS[c.status] || "○"),
      h("span", { class: "c-label" }, c.label), h("span", { class: "c-detail" }, c.detail));
    if (c.findings && c.findings.length) {
      return h("li", { class: `check-${c.status}` }, h("details", {}, h("summary", {},
        h("span", { class: "mark" }, CHECK_MARKS[c.status] || "○"), h("span", { class: "c-label" }, c.label),
        h("span", { class: "c-detail" }, c.detail)), h("ul", { class: "findings" }, c.findings.map((f) => h("li", {}, f)))));
    }
    return row;
  }));
  const chosen = history[comp.chosen];
  return h("div", { class: "comp-box scorecard" },
    h("h3", {}, "自己点検"),
    h("div", { class: "sc-top" }, ring, h("div", {},
      h("p", { class: "hint" }, "ソフトウェアが楽譜を音楽理論の観点で点検した結果です。"
        + (history.length > 1 ? "初稿の点検結果は Claude に返され、推敲に使われました。" : "")),
      versions)),
    checks,
    comp.notes || (chosen && chosen.notes) ? h("div", { class: "comp-notes" }, h("strong", {}, "作曲メモ"),
      h("p", {}, comp.notes || chosen.notes)) : null);
}
