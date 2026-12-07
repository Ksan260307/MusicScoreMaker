/* Music Score Maker — web UI (no framework). All text from the server is inserted with textContent. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const KIND_LABELS = { melody: "メロディ", bass: "ベース", harmony: "伴奏（和音）", drums: "ドラム" };
const FAMILY_LABELS = {
  keyboard: "鍵盤", voice: "ボーカル", guitar: "ギター", bass: "ベース", ukulele: "ウクレレ",
  strings: "弦楽器", wind: "木管楽器", brass: "金管楽器", drums: "ドラム",
};
const STATUS_LABELS = { queued: "待機中", running: "実行中", done: "完了", error: "失敗", cancelled: "中止" };
const JOB_KIND_LABELS = { analysis: "解析", arrangement: "Claude のアレンジ" };
const CHORD_PREVIEW_BARS = 48;

const state = {
  info: null,
  job: null,          // current job view (GET /api/jobs/{id})
  pollToken: 0,
  parts: [],
  builtFor: null,     // job id whose score was built automatically
  score: null,
  osmd: null,
  zoom: 1.0,
  upload: null,       // running XMLHttpRequest
  file: null,
  showAllChords: false,
};

// ---------------------------------------------------------------------------- helpers
function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else if (k === "checked" || k === "disabled" || k === "selected") el[k] = true;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

/** Replace an element's children; like h(), skips null/false and flattens arrays. */
function fill(el, ...kids) {
  el.replaceChildren(...kids.flat(Infinity).filter((c) => c != null && c !== false)
    .map((c) => (c instanceof Node ? c : document.createTextNode(String(c)))));
  return el;
}

function selectEl(options, value, onchange, props = {}) {
  const sel = h("select", props);
  for (const o of options) {
    if (o.group) {
      const g = h("optgroup", { label: o.group });
      for (const x of o.options) g.append(h("option", { value: x.value, selected: String(x.value) === String(value) }, x.label));
      sel.append(g);
    } else {
      sel.append(h("option", { value: o.value, selected: String(o.value) === String(value) }, o.label));
    }
  }
  if (onchange) sel.addEventListener("change", () => onchange(sel.value));
  return sel;
}

function show(el, on = true) { (typeof el === "string" ? $(el) : el).classList.toggle("hidden", !on); }

function errorText(data, status) {
  const d = data && data.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) {
    return d.map((e) => {
      const where = (e.loc || []).filter((x) => x !== "body").join(".");
      return where ? `${where}: ${e.msg}` : e.msg;
    }).join(" / ");
  }
  if (status === 413) return "ファイルが大きすぎます";
  return `エラーが発生しました（HTTP ${status}）`;
}

async function api(path, { method = "GET", body } = {}) {
  const opts = { method, headers: {} };
  if (method !== "GET") opts.headers["X-MSM-Client"] = "1";
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let r;
  try {
    r = await fetch(path, opts);
  } catch (e) {
    throw new Error("サーバーに接続できませんでした。msm serve が動いているか確認してください。");
  }
  let data = null;
  try { data = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) {
    const err = new Error(errorText(data, r.status));
    err.status = r.status;
    throw err;
  }
  return data;
}

function uploadForm(form, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    state.upload = x;
    x.open("POST", "/api/jobs");
    x.setRequestHeader("X-MSM-Client", "1");
    x.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    x.onload = () => {
      state.upload = null;
      let d = null;
      try { d = JSON.parse(x.responseText); } catch (e) { /* ignore */ }
      if (x.status >= 200 && x.status < 300) resolve(d);
      else reject(new Error(errorText(d, x.status)));
    };
    x.onerror = () => { state.upload = null; reject(new Error("アップロードに失敗しました（サーバーに接続できません）")); };
    x.onabort = () => { state.upload = null; reject(new Error("アップロードを中止しました")); };
    x.send(form);
  });
}

let toastTimer = null;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 3500);
}

function openDialog(title, content, buttons) {
  const dlg = $("#dialog");
  $("#dialog-title").textContent = title;
  fill($("#dialog-content"), content);
  const actions = $("#dialog-actions");
  actions.replaceChildren();
  return new Promise((resolve) => {
    for (const b of buttons) {
      actions.append(h("button", { type: "button", class: b.primary ? "primary" : "ghost",
        onclick: () => { dlg.close(); resolve(b.value); } }, b.label));
    }
    dlg.onclose = () => resolve(undefined);
    dlg.showModal();
  });
}

function fmtTime(sec) {
  sec = Math.max(0, Math.round(sec));
  return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
}

function ago(ts) {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return "たった今";
  if (s < 3600) return `${Math.floor(s / 60)} 分前`;
  if (s < 86400) return `${Math.floor(s / 3600)} 時間前`;
  return new Date(ts * 1000).toLocaleString("ja-JP");
}

const fmtInt = (n) => Number(n || 0).toLocaleString("ja-JP");
const instById = (id) => state.info.instruments.find((i) => i.id === id);
const diffLabel = (k) => (state.info.difficulty[k] || {}).label || "";

// ---------------------------------------------------------------------------- init
async function init() {
  try {
    state.info = await api("/api/info");
  } catch (e) {
    $("#main").replaceChildren(h("section", { class: "card" }, h("h2", {}, "サーバーに接続できません"),
      h("p", {}, e.message)));
    return;
  }
  setupInput();
  setupParts();
  setupScore();
  setupArrange();
  setupHistory();
  $("#btn-new").addEventListener("click", () => { location.hash = ""; route(); });
  $("#brand").addEventListener("click", (e) => { e.preventDefault(); location.hash = ""; route(); });
  window.addEventListener("hashchange", route);
  route();
}

function route() {
  const m = location.hash.match(/^#\/job\/([0-9a-f]{12})$/);
  if (m && cap.active) abortCapture("別の画面を開いたため、取り込みをやめました。");
  if (m) openJob(m[1]);
  else showHome();
}

function hideJobCards() {
  for (const id of ["#sec-progress", "#sec-analysis", "#sec-arrinfo", "#sec-parts", "#sec-score", "#sec-arrange"]) show(id, false);
}

function showHome() {
  state.pollToken++;
  state.job = null;
  hideJobCards();
  show("#sec-input");
  renderRecent();
  document.title = "Music Score Maker";
}

// ---------------------------------------------------------------------------- input
function setupInput() {
  const info = state.info;
  $("#dz-sub").textContent = `MP3 / WAV / FLAC / M4A / MP4 / MIDI など（${info.max_upload_mb} MB まで）。`
    + "保存した解析結果・編曲の JSON も開けます。";
  const input = $("#file-input");
  input.accept = "audio/*,video/*,.mid,.midi,.smf,.kar,.json,.mkv,.webm";
  input.addEventListener("change", () => input.files[0] && chooseFile(input.files[0]));
  const dz = $("#dropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("over");
    if (e.dataTransfer.files[0]) chooseFile(e.dataTransfer.files[0]);
  });
  for (const tab of $$(".tab")) {
    tab.addEventListener("click", () => {
      for (const t of $$(".tab")) {
        t.classList.toggle("active", t === tab);
        t.setAttribute("aria-selected", String(t === tab));
      }
      for (const p of $$(".tab-panel")) show(p, p.dataset.panel === tab.dataset.tab);
      $("#input-error").textContent = "";
      $("#btn-analyze").textContent = tab.dataset.tab === "capture" ? "取り込みを開始" : "解析を開始";
    });
  }
  setupCapture();
  $("#opt-separation").addEventListener("change", updateDemucsNote);
  updateDemucsNote();
  $("#btn-analyze").addEventListener("click", startAnalysis);
  $("#url-input").addEventListener("keydown", (e) => { if (e.key === "Enter") startAnalysis(); });
  $("#btn-cancel").addEventListener("click", cancelJob);
  $("#btn-retry").addEventListener("click", () => { location.hash = ""; route(); });
}

function chooseFile(file) {
  state.file = file;
  const el = $("#dz-file");
  el.textContent = `${file.name}（${(file.size / 1024 / 1024).toFixed(1)} MB）`;
  show(el);
  $("#input-error").textContent = "";
}

function activeTab() { return $(".tab.active").dataset.tab; }

function needsDemucsDownload() {
  const d = state.info.demucs;
  const sep = $("#opt-separation").value;
  return d.installed && !d.weights_cached && (sep === "auto" || sep === "demucs");
}

function updateDemucsNote() {
  const d = state.info.demucs;
  const sep = $("#opt-separation").value;
  const note = $("#demucs-note");
  let text = "";
  if (needsDemucsDownload()) {
    text = "Demucs の学習済みモデル（htdemucs、約 80 MB）は、音声ファイルを初めて解析するときに配布元"
      + "（dl.fbaipublicfiles.com）から自動でダウンロードされます。解析の開始前に確認します。";
  } else if (!d.installed && sep === "demucs") {
    text = "Demucs がインストールされていません（pip install demucs）。";
  } else if (!d.installed && sep === "auto") {
    text = "Demucs が無いため、内蔵の簡易分離を使います。";
  }
  note.textContent = text;
  show(note, !!text);
}

function analysisOptions() {
  const out = {};
  for (const key of ["separation", "transcription", "melody_engine", "chord_vocabulary", "time_signature", "bpm",
    "key", "offset", "duration"]) {
    const v = $(`#opt-${key}`).value.trim();
    if (v !== "") out[key] = v;
  }
  out.drums = $("#opt-drums").checked;
  return out;
}

async function startAnalysis() {
  const err = $("#input-error");
  err.textContent = "";
  if (activeTab() === "capture") { await startCapture(); return; }
  const options = analysisOptions();
  const form = new FormData();
  let label;
  if (activeTab() === "file") {
    const f = state.file;
    if (!f) { err.textContent = "ファイルを選んでください"; return; }
    if (f.size > state.info.max_upload_mb * 1024 * 1024) {
      err.textContent = `ファイルが大きすぎます（上限 ${state.info.max_upload_mb} MB）`;
      return;
    }
    const lower = f.name.toLowerCase();
    const isAudio = !/\.(mid|midi|smf|kar|json)$/.test(lower);
    if (isAudio && !(await confirmDemucs(options))) return;
    form.append("file", f, f.name);
    label = f.name;
  } else {
    const url = $("#url-input").value.trim();
    if (!url) { err.textContent = "URL を入力してください"; return; }
    if (!(await confirmDemucs(options))) return;
    form.append("url", url);
    label = url;
  }
  form.append("options", JSON.stringify(options));
  await submitForm(form, label);
}

/** Upload a new job (file, URL or capture) and open it. */
async function submitForm(form, label) {
  const err = $("#input-error");
  $("#btn-analyze").disabled = true;
  showUploadProgress(label);
  try {
    const job = await uploadForm(form, (frac) => {
      $("#prog-fill").style.width = `${Math.round(frac * 100)}%`;
      $("#prog-msg").textContent = `アップロード中… ${Math.round(frac * 100)}%`;
    });
    location.hash = `#/job/${job.id}`;
  } catch (e) {
    show("#sec-progress", false);
    show("#sec-input");
    err.textContent = e.message;
  } finally {
    $("#btn-analyze").disabled = false;
  }
}

async function confirmDemucs(options) {
  if (!needsDemucsDownload()) return true;
  const choice = await openDialog("音源分離モデルのダウンロード", [
    h("p", {}, "音源分離（Demucs）を初めて使うため、学習済みモデル htdemucs（約 80 MB）を "
      + "dl.fbaipublicfiles.com からダウンロードします。ダウンロードは初回だけです。"),
    h("p", { class: "hint" }, "ダウンロードしない場合は、内蔵の簡易分離で解析します（精度は下がります）。"),
  ], [
    { label: "キャンセル", value: "cancel" },
    { label: "簡易分離で解析", value: "builtin" },
    { label: "ダウンロードして解析", value: "download", primary: true },
  ]);
  if (choice === "builtin") {
    options.separation = "builtin";
    return true;
  }
  return choice === "download";
}

function showUploadProgress(label) {
  show("#sec-input", false);
  hideJobCards();
  show("#sec-progress");
  $("#prog-kind").textContent = "アップロード";
  $("#prog-title").textContent = label;
  $("#prog-fill").style.width = "0%";
  $("#prog-fill").classList.remove("indeterminate");
  $("#prog-msg").textContent = "アップロード中…";
  show("#prog-error", false);
  show("#prog-actions", false);
  show("#btn-cancel");
}

// ---------------------------------------------------------------------------- playback capture
// The browser records what a tab plays (getDisplayMedia, with the user's choice of tab) and uploads it for
// analysis. YouTube videos play in YouTube's own embedded player in this page; nothing is downloaded.
const YT_STATE = { ENDED: 0, PLAYING: 1, PAUSED: 2, BUFFERING: 3 };
const MIN_CAPTURE_SECONDS = 5;
const cap = {
  ytId: null, player: null, ytReady: false, ytFailed: false, apiPromise: null, autoTitle: "",
  active: false, finishing: false, embed: false, options: null, stream: null, rec: null, chunks: [], mime: "",
  ctx: null, analyser: null, buf: null, timer: null, recording: false, recMs: 0, recSince: 0, startedAt: 0,
  heardAt: 0, quietSince: 0, metered: false,
};

/** The 11-character video ID of a YouTube URL (watch, youtu.be, shorts, live, embed, music), or null. */
function youtubeId(text) {
  let u;
  try { u = new URL(String(text).trim()); } catch (e) { return null; }
  if (u.protocol !== "https:" && u.protocol !== "http:") return null;
  const host = u.hostname.toLowerCase().replace(/^(www|m|music)\./, "");
  let id = null;
  if (host === "youtu.be") id = u.pathname.split("/")[1];
  else if (host === "youtube.com" || host === "youtube-nocookie.com") {
    if (u.pathname === "/watch") id = u.searchParams.get("v");
    else {
      const m = u.pathname.match(/^\/(?:embed|shorts|live|v)\/([^/]+)/);
      if (m) id = m[1];
    }
  }
  return id && /^[A-Za-z0-9_-]{11}$/.test(id) ? id : null;
}

/** Why this browser cannot capture (empty when it can). */
function captureSupport() {
  if (!window.isSecureContext) {
    return "この機能は、ブラウザの制限により http://127.0.0.1 または http://localhost で開いたときだけ使えます。";
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia || !window.MediaRecorder) {
    return "このブラウザは再生中の音の取り込みに対応していません。パソコンの Chrome か Edge で開いてください。";
  }
  return "";
}

function setupCapture() {
  const c = state.info.capture || {};
  show("#cap-yt", !!c.youtube);
  const url = $("#cap-url");
  let timer = null;
  url.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(onCaptureUrl, 500); });
  url.addEventListener("change", onCaptureUrl);
  url.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); onCaptureUrl(); } });
  $("#btn-cap-stop").addEventListener("click", () => finishCapture("stopped"));
  $("#btn-cap-abort").addEventListener("click", () => abortCapture(""));
  const msg = captureSupport();
  $("#cap-unsupported").textContent = msg;
  show("#cap-unsupported", !!msg);
  window.addEventListener("beforeunload", (e) => { if (cap.active) { e.preventDefault(); e.returnValue = ""; } });
  renderCaptureSteps();
}

function renderCaptureSteps() {
  const steps = cap.ytId ? [
    "「取り込みを開始」を押すと共有の確認が出ます。「このタブ」を共有し、「タブの音声も共有する」がオンになっていることを確かめてください。",
    "動画が最初から再生され、再生している間の音だけを取り込みます（一時停止・読み込み中は止まります）。",
    "動画が終わると自動で解析を始めます。途中までにするときは「停止して解析」を押してください。",
  ] : [
    (state.info.capture || {}).youtube
      ? "YouTube の URL を上に入れると、この画面で再生して取り込めます。別のタブで再生する場合は、そのタブで曲を開いておきます。"
      : "解析したい曲を別のタブで開いておきます。",
    "「取り込みを開始」を押し、共有するタブとしてその曲のタブを選び、「タブの音声も共有する」をオンにして共有します。",
    "曲を最初から再生し、終わったら「停止して解析」を押します。",
  ];
  fill($("#cap-steps"), steps.map((s) => h("li", {}, s)));
}

function setYtMessage(text, link) {
  const el = $("#cap-yt-msg");
  fill(el, text, link ? [" ", link] : null);
  show(el, !!text);
}

function onCaptureUrl() {
  if (cap.active) return;
  const text = $("#cap-url").value.trim();
  const id = text ? youtubeId(text) : null;
  setYtMessage(text && !id ? "YouTube の動画の URL を入力してください（例: https://www.youtube.com/watch?v=…）。" : "");
  if (id === cap.ytId) return;
  unloadPlayer();
  cap.ytId = id;
  if (id) loadPlayer(id);
  renderCaptureSteps();
}

function loadYouTubeApi() {
  if (window.YT && window.YT.Player) return Promise.resolve(window.YT);
  if (cap.apiPromise) return cap.apiPromise;
  cap.apiPromise = new Promise((resolve, reject) => {
    const previous = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => {
      if (typeof previous === "function") previous();
      resolve(window.YT);
    };
    const s = document.createElement("script");
    s.src = state.info.capture.youtube_api;
    s.async = true;
    s.onerror = () => {
      cap.apiPromise = null;
      s.remove();
      reject(new Error("YouTube のプレーヤーを読み込めませんでした。インターネットに接続されているか確認してください。"));
    };
    document.head.append(s);
  });
  return cap.apiPromise;
}

async function loadPlayer(id) {
  const c = state.info.capture;
  const params = new URLSearchParams({ enablejsapi: "1", playsinline: "1", rel: "0", origin: location.origin });
  // YouTube's player needs to know which page embeds it: send the origin (this page itself sends no referrer)
  const frame = h("iframe", {
    src: `${c.youtube_embed}/embed/${id}?${params}`, title: "YouTube 動画プレーヤー",
    allow: "autoplay; encrypted-media; picture-in-picture; fullscreen", allowfullscreen: true,
    referrerpolicy: "strict-origin-when-cross-origin",
  });
  fill($("#cap-player"), frame);
  show("#cap-player-box");
  Object.assign(cap, { ytReady: false, ytFailed: false });
  try {
    const YT = await loadYouTubeApi();
    if (cap.ytId !== id) return;
    cap.player = new YT.Player(frame, {
      events: {
        onReady: () => { if (cap.ytId === id) { cap.ytReady = true; refreshYtTitle(); } },
        onStateChange: (e) => { if (cap.ytId === id) onPlayerState(e.data); },
        onError: (e) => { if (cap.ytId === id) onPlayerError(e.data); },
      },
    });
  } catch (e) {
    if (cap.ytId === id) setYtMessage(e.message);
  }
}

function unloadPlayer() {
  if (cap.player && typeof cap.player.destroy === "function") {
    try { cap.player.destroy(); } catch (e) { /* already gone */ }
  }
  fill($("#cap-player"));
  show("#cap-player-box", false);
  Object.assign(cap, { player: null, ytReady: false, ytFailed: false });
}

function refreshYtTitle() {
  let title = "";
  try { title = (cap.player.getVideoData() || {}).title || ""; } catch (e) { return; }
  const input = $("#cap-title");
  if (title && (!input.value.trim() || input.value === cap.autoTitle)) {
    input.value = title;
    cap.autoTitle = title;
  }
}

function onPlayerError(code) {
  cap.ytFailed = true;
  const watch = h("a", { href: `https://www.youtube.com/watch?v=${cap.ytId}`, target: "_blank", rel: "noopener noreferrer" },
    "YouTube で開く");
  const messages = {
    2: "URL の動画 ID が正しくありません。",
    5: "この動画はこの画面のプレーヤーでは再生できません。",
    100: "動画が見つかりません（削除されたか、非公開です）。",
  };
  const text = messages[code] || "この動画は、ほかのサイトでの再生（埋め込み）が許可されていません。"
    + "YouTube で開いて再生し、URL 欄を空にしてから「取り込みを開始」でそのタブを選んでください。";
  setYtMessage(text, code === 2 || code === 100 ? null : watch);
  if (cap.active && cap.embed) abortCapture("動画を再生できなかったため、取り込みをやめました。");
}

function onPlayerState(s) {
  refreshYtTitle();
  if (!cap.active || !cap.embed) return;
  if (s === YT_STATE.PLAYING) recStart();
  else if (s === YT_STATE.PAUSED) recPause("一時停止中（再生を再開すると続きから取り込みます）");
  else if (s === YT_STATE.BUFFERING) recPause("読み込み中…");
  else if (s === YT_STATE.ENDED) finishCapture("ended");
}

function displayMediaOptions(embed) {
  return {
    video: { displaySurface: "browser", frameRate: 1 },  // the browser requires video; only the sound is used
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, suppressLocalAudioPlayback: false },
    preferCurrentTab: embed,
    selfBrowserSurface: embed ? "include" : "exclude",
    surfaceSwitching: "exclude",
    systemAudio: "include",
  };
}

async function startCapture() {
  const err = $("#input-error");
  const unsupported = captureSupport();
  if (unsupported) { err.textContent = unsupported; return; }
  if (cap.active) return;
  const embed = !!cap.ytId;
  if (embed && (!cap.ytReady || cap.ytFailed)) {
    err.textContent = cap.ytFailed ? "この動画はこの画面で再生できません（上の案内を見てください）。"
      : "YouTube のプレーヤーを準備しています。表示されてからもう一度押してください。";
    return;
  }
  const options = analysisOptions();
  if (!(await confirmDemucs(options))) return;
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia(displayMediaOptions(embed));
  } catch (e) {
    err.textContent = e && e.name === "NotAllowedError" ? "共有がキャンセルされたため、取り込みを開始しませんでした。"
      : `取り込みを開始できませんでした（${(e && e.message) || e}）。`;
    return;
  }
  if (!stream.getAudioTracks().length) {
    for (const t of stream.getTracks()) t.stop();
    err.textContent = "音声が共有されていません。もう一度「取り込みを開始」を押し、共有するタブを選んで"
      + "「タブの音声も共有する」をオンにしてください（ウィンドウ単位の共有では音声を取り込めません。"
      + "Firefox と Safari はタブの音声の取り込みに対応していません）。";
    return;
  }
  beginCapture(stream, { embed, options });
}

/** Record ``stream`` (its audio). Split from startCapture so any MediaStream can be used. */
function beginCapture(stream, { embed = false, options = analysisOptions() } = {}) {
  for (const t of stream.getVideoTracks()) t.stop();
  const tracks = stream.getAudioTracks();
  const audio = new MediaStream(tracks);
  const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]
    .find((m) => MediaRecorder.isTypeSupported(m)) || "";
  const rec = new MediaRecorder(audio, mime ? { mimeType: mime, audioBitsPerSecond: 192000 } : {});
  Object.assign(cap, {
    active: true, finishing: false, embed, options, stream, rec, chunks: [], mime: rec.mimeType || mime,
    recording: false, recMs: 0, recSince: 0, startedAt: performance.now(), heardAt: 0, quietSince: 0, metered: false,
  });
  rec.ondataavailable = (e) => { if (e.data && e.data.size) cap.chunks.push(e.data); };
  for (const t of tracks) t.addEventListener("ended", () => finishCapture("share-ended"));
  try {  // level meter (not connected to the speakers)
    cap.ctx = new AudioContext();
    cap.analyser = cap.ctx.createAnalyser();
    cap.analyser.fftSize = 2048;
    cap.ctx.createMediaStreamSource(audio).connect(cap.analyser);
    cap.buf = new Float32Array(cap.analyser.fftSize);
    cap.ctx.resume().catch(() => {});
    cap.metered = true;
  } catch (e) {
    cap.ctx = null;
    cap.analyser = null;
  }
  showCaptureLive(true);
  if (embed) {
    setCaptureStatus("YouTube の再生を待っています…", false);
    try {
      cap.player.seekTo(0, true);
      cap.player.playVideo();
    } catch (e) { /* the user can press play */ }
  } else {
    recStart();
  }
  cap.timer = setInterval(captureTick, 200);
}

function setCaptureStatus(text, on) {
  $("#cap-status").textContent = text;
  $("#cap-dot").classList.toggle("on", on);
}

function recStart() {
  if (!cap.active || cap.finishing) return;
  if (cap.rec.state === "inactive") cap.rec.start(1000);
  else if (cap.rec.state === "paused") cap.rec.resume();
  else return;
  cap.recording = true;
  cap.recSince = performance.now();
  setCaptureStatus("取り込み中", true);
}

function recPause(label) {
  if (!cap.active || !cap.rec || cap.rec.state !== "recording") return;
  cap.rec.pause();
  cap.recMs += performance.now() - cap.recSince;
  cap.recording = false;
  setCaptureStatus(label, false);
}

const recordedSeconds = () => (cap.recMs + (cap.recording ? performance.now() - cap.recSince : 0)) / 1000;

function captureTick() {
  if (!cap.active) return;
  const now = performance.now();
  const limit = (state.info.capture || {}).max_seconds || 900;
  const sec = recordedSeconds();
  $("#cap-time").textContent = `${fmtTime(sec)}（最長 ${Math.round(limit / 60)} 分）`;
  let level = 0;
  if (cap.analyser) {
    cap.analyser.getFloatTimeDomainData(cap.buf);
    let sum = 0;
    for (const v of cap.buf) sum += v * v;
    const rms = Math.sqrt(sum / cap.buf.length);
    level = Math.min(1, Math.max(0, (20 * Math.log10(rms + 1e-9) + 60) / 60));
    if (rms > 0.003) { cap.heardAt = now; cap.quietSince = 0; } else if (!cap.quietSince) cap.quietSince = now;
  }
  $("#cap-meter").style.width = `${Math.round(level * 100)}%`;
  let hint = "";
  if (cap.metered && cap.recording && !cap.heardAt && sec > 6) {
    hint = "音が届いていません。曲が再生されているか、共有で「タブの音声も共有する」をオンにしたかを確認してください。";
  } else if (cap.embed && !cap.recording && sec === 0 && now - cap.startedAt > 8000) {
    hint = "再生が始まらない場合は、動画の再生ボタンを押してください。";
  } else if (!cap.embed && cap.heardAt && cap.quietSince && now - cap.quietSince > 8000) {
    hint = "音が止まっています。曲が終わったら「停止して解析」を押してください。";
  }
  $("#cap-hint").textContent = hint;
  if (sec >= limit) finishCapture("limit");
}

function stopRecorder() {
  return new Promise((resolve) => {
    const rec = cap.rec;
    const blob = () => (cap.chunks.length ? new Blob(cap.chunks, { type: cap.mime || "audio/webm" }) : null);
    if (!rec || rec.state === "inactive") { resolve(blob()); return; }
    rec.onstop = () => resolve(blob());
    try { rec.stop(); } catch (e) { resolve(blob()); }
  });
}

function releaseCapture() {
  clearInterval(cap.timer);
  if (cap.stream) for (const t of cap.stream.getTracks()) t.stop();
  if (cap.ctx) cap.ctx.close().catch(() => {});
  Object.assign(cap, { active: false, finishing: false, stream: null, rec: null, chunks: [], ctx: null, analyser: null,
    buf: null, timer: null, recording: false });
  showCaptureLive(false);
}

function showCaptureLive(on) {
  show("#cap-live", on);
  show("#btn-analyze", !on);
  $("#cap-url").disabled = on;
  for (const t of $$(".tab")) t.disabled = on;
  if (on) {
    $("#cap-meter").style.width = "0%";
    $("#cap-hint").textContent = "";
    $("#cap-time").textContent = "0:00";
    $("#input-error").textContent = "";
  }
}

async function finishCapture(reason) {
  if (!cap.active || cap.finishing) return;
  cap.finishing = true;
  if (cap.recording) { cap.recMs += performance.now() - cap.recSince; cap.recording = false; }
  if (cap.embed && cap.player && reason !== "ended") {
    try { cap.player.pauseVideo(); } catch (e) { /* ignore */ }
  }
  const seconds = cap.recMs / 1000;
  const silent = cap.metered && !cap.heardAt;
  const { options, embed } = cap;
  const blob = await stopRecorder();
  releaseCapture();
  const err = $("#input-error");
  if (!blob || seconds < MIN_CAPTURE_SECONDS) {
    err.textContent = `取り込んだ音が短すぎます（${MIN_CAPTURE_SECONDS} 秒以上必要です）。`;
    return;
  }
  if (silent) {
    err.textContent = "音が取り込まれていませんでした（無音）。共有するときに「タブの音声も共有する」をオンにしてください。";
    return;
  }
  if (blob.size > state.info.max_upload_mb * 1024 * 1024) {
    err.textContent = `取り込んだ音が大きすぎます（上限 ${state.info.max_upload_mb} MB）。`;
    return;
  }
  if (reason === "limit") toast("最長の長さに達したため、ここまでの音を解析します。");
  else if (reason === "share-ended") toast("共有が停止されたため、ここまでの音を解析します。");
  const ext = /mp4/.test(blob.type) ? ".m4a" : /ogg/.test(blob.type) ? ".ogg" : ".webm";
  const title = $("#cap-title").value.trim();
  const form = new FormData();
  form.append("origin", "capture");
  form.append("file", blob, `capture${ext}`);
  form.append("options", JSON.stringify(options));
  if (title) form.append("title", title);
  if (embed && cap.ytId) form.append("youtube_id", cap.ytId);
  await submitForm(form, title || "再生中の音");
}

function abortCapture(message) {
  if (!cap.active) return;
  cap.finishing = true;
  if (cap.rec && cap.rec.state !== "inactive") {
    cap.rec.ondataavailable = null;
    cap.rec.onstop = null;
    try { cap.rec.stop(); } catch (e) { /* ignore */ }
  }
  if (cap.embed && cap.player) {
    try { cap.player.pauseVideo(); } catch (e) { /* ignore */ }
  }
  releaseCapture();
  $("#input-error").textContent = message || "";
}

// ---------------------------------------------------------------------------- jobs
async function openJob(id) {
  const token = ++state.pollToken;
  let job;
  try {
    job = await api(`/api/jobs/${id}`);
  } catch (e) {
    if (token !== state.pollToken) return;
    toast(e.message);
    location.hash = "";
    showHome();
    return;
  }
  if (token !== state.pollToken) return;
  show("#sec-input", false);
  if (job.status === "queued" || job.status === "running") {
    renderProgress(job);
    pollJob(id, token);
  } else if (job.status === "done") {
    renderDone(job);
  } else {
    renderProgress(job);
  }
}

function pollJob(id, token) {
  setTimeout(async () => {
    if (token !== state.pollToken) return;
    let job;
    try {
      job = await api(`/api/jobs/${id}`);
    } catch (e) {
      if (token !== state.pollToken) return;
      if (e.status === 404) { toast(e.message); location.hash = ""; return; }
      pollJob(id, token);  // transient: keep trying
      return;
    }
    if (token !== state.pollToken) return;
    if (job.status === "done") renderDone(job);
    else {
      renderProgress(job);
      if (job.status === "queued" || job.status === "running") pollJob(id, token);
    }
  }, 800);
}

function renderProgress(job) {
  state.job = job;
  hideJobCards();
  show("#sec-progress");
  document.title = `${job.title} - Music Score Maker`;
  $("#prog-kind").textContent = JOB_KIND_LABELS[job.kind] || job.kind;
  $("#prog-title").textContent = job.title;
  const active = job.status === "queued" || job.status === "running";
  const fill = $("#prog-fill");
  const indeterminate = active && job.kind === "arrangement";
  fill.classList.toggle("indeterminate", indeterminate);
  fill.style.width = `${Math.round((job.progress || 0) * 100)}%`;
  let msg = job.status === "queued" ? "順番を待っています…" : job.message;
  if (active) msg += `（経過 ${fmtTime(Date.now() / 1000 - job.created)}）`;
  $("#prog-msg").textContent = msg;
  show("#btn-cancel", active);
  const errBox = $("#prog-error");
  errBox.textContent = job.status === "error" ? job.error || "失敗しました" : "";
  show(errBox, job.status === "error");
  show("#prog-actions", !active);
}

async function cancelJob() {
  if (state.upload) { state.upload.abort(); return; }
  if (!state.job) return;
  try {
    await api(`/api/jobs/${state.job.id}/cancel`, { method: "POST" });
    $("#prog-msg").textContent = "中止しています…";
  } catch (e) {
    toast(e.message);
  }
}

function renderDone(job) {
  const fresh = !state.job || state.job.id !== job.id || state.job.status !== "done";
  state.job = job;
  document.title = `${job.title} - Music Score Maker`;
  show("#sec-progress", false);
  show("#sec-input", false);
  renderArrangementInfo(job);
  renderAnalysis(job);
  if (fresh) {
    state.parts = job.parts.map((p) => ({ ...p }));
    state.showAllChords = false;
    $("#show-all-parts").checked = false;
    $("#sc-title").value = job.title;
    $("#sc-composer").value = "";
    $("#sc-arranger").value = job.kind === "arrangement" ? "Claude" : "";
    $("#parts-error").textContent = "";
  }
  renderParts();
  show("#sec-parts");
  renderArrangeCard(job);
  if (fresh || state.builtFor !== job.id) {
    show("#sec-score", false);
    if (state.parts.some((p) => p.enabled)) buildScore(true);
  } else {
    show("#sec-score", !!state.score);
  }
}

// ---------------------------------------------------------------------------- analysis view
function stat(label, value, sub) {
  return h("div", { class: "stat" }, h("div", { class: "label" }, label), h("div", { class: "value" }, value),
    sub ? h("div", { class: "sub" }, sub) : null);
}

function renderAnalysis(job) {
  const a = job.analysis;
  const sec = $("#sec-analysis");
  const isArr = job.kind === "arrangement";
  const head = h("div", { class: "card-head" },
    h("h2", {}, isArr ? "曲の情報（アレンジ後）" : "解析結果"),
    h("div", { class: "downloads" }, h("a", { href: `/api/jobs/${job.id}/analysis.json`, download: "" }, "解析結果 JSON")));
  const others = a.key.candidates.filter((k) => k !== a.key.name).slice(0, 3);
  const stats = h("div", { class: "stats" },
    stat("調", a.key.japanese, `${a.key.name}${isArr ? "" : `・確からしさ ${Math.round(a.key.confidence * 100)}%`}`
      + (others.length && !isArr ? `（候補: ${others.join(", ")}）` : "")),
    stat("テンポ", `♩ = ${a.tempo}`),
    stat("拍子", a.time_signature),
    stat("小節数", `${a.measures} 小節`),
    stat("長さ", fmtTime(a.duration)),
    a.separation ? stat("音源分離", a.separation) : null);
  const warnings = a.warnings.length ? h("ul", { class: "warnings" }, a.warnings.map((w) => h("li", {}, w))) : null;

  // where the audio came from (links only to http(s): a reopened JSON file may say anything)
  const src = a.source || {};
  const origin = { capture: src.url ? "YouTube の再生音（取り込み）" : "再生中の音（取り込み）", url: "URL" }[src.type];
  const link = typeof src.url === "string" && /^https?:\/\//i.test(src.url)
    ? h("a", { href: src.url, target: "_blank", rel: "noopener noreferrer" }, src.title || src.url) : null;
  const sourceLine = origin && !isArr ? h("p", { class: "hint source-line" }, `音源: ${origin}`, link ? ["・", link] : null)
    : null;

  // chords
  let chords = null;
  if (a.has_chords) {
    const limit = state.showAllChords ? a.chords.length : Math.min(a.chords.length, CHORD_PREVIEW_BARS);
    const grid = h("div", { class: "chord-grid" });
    for (let i = 0; i < limit; i++) {
      const row = a.chords[i];
      grid.append(h("div", { class: "bar-cell" }, h("div", { class: "no" }, i + 1),
        row.length ? row.map(([pos, label]) => h("span", {
          class: label === "N.C." ? "ch nc" : "ch", title: `${i + 1} 小節目・${pos} 拍（四分音符）目から`,
        }, label)) : h("span", { class: "ch nc" }, "—")));
    }
    const more = a.chords.length > limit
      ? h("button", { type: "button", class: "link more", onclick: () => { state.showAllChords = true; renderAnalysis(job); } },
        `すべての小節を表示（${a.chords.length} 小節）`) : null;
    chords = [h("h3", {}, "コード進行"), grid, more];
  }

  // tracks
  const rows = a.tracks.map((t) => h("tr", {},
    h("td", {}, t.label, t.derived ? h("span", { class: "badge gray", style: "margin-left:.4rem" }, "抽出") : null),
    h("td", {}, KIND_LABELS[t.kind] || t.kind),
    h("td", {}, t.kind === "drums" ? `${fmtInt(t.count)} 打` : `${fmtInt(t.count)} 音`),
    h("td", {}, t.range ? `${t.range[0]} 〜 ${t.range[1]}` : "—"),
    h("td", {}, t.kind === "drums" ? "—" : t.polyphony),
    h("td", {}, t.engine || "—")));
  const table = h("div", { class: "table-wrap" }, h("table", {},
    h("thead", {}, h("tr", {}, ["トラック", "種類", "音数", "音域", "平均同時発音数", "採譜エンジン"].map((x) => h("th", {}, x)))),
    h("tbody", {}, rows)));
  fill(sec, head, sourceLine, stats, warnings, chords, h("h3", {}, "トラック"), table);
  show(sec);
}

function renderArrangementInfo(job) {
  const sec = $("#sec-arrinfo");
  const arr = job.arrangement;
  if (!arr) { show(sec, false); return; }
  const u = arr.usage || {};
  const usage = [];
  if (u.input_tokens != null) usage.push(`入力 ${fmtInt(u.input_tokens)}`);
  if (u.cache_read_input_tokens) usage.push(`キャッシュ読み込み ${fmtInt(u.cache_read_input_tokens)}`);
  if (u.cache_creation_input_tokens) usage.push(`キャッシュ書き込み ${fmtInt(u.cache_creation_input_tokens)}`);
  if (u.output_tokens != null) usage.push(`出力 ${fmtInt(u.output_tokens)}`);
  const req = arr.request || {};
  const reqBits = [];
  if (req.instruction) reqBits.push(`指示: ${req.instruction}`);
  if (req.instruments && req.instruments.length) {
    reqBits.push(`楽器: ${req.instruments.map((i) => (instById(i) || { name: i }).name).join("、")}`);
  }
  if (req.difficulty) reqBits.push(`難易度: ${req.difficulty}（${diffLabel(req.difficulty)}）`);
  if (req.style) reqBits.push(`スタイル: ${req.style}`);
  const parentBtn = job.parent ? h("button", { type: "button", class: "ghost",
    onclick: () => { location.hash = `#/job/${job.parent}`; } }, "元の解析を開く") : null;
  fill(sec,
    h("div", { class: "card-head" },
      h("div", {}, h("div", { class: "kicker" }, "Claude のアレンジ"), h("h2", {}, arr.title || "アレンジ")),
      h("div", { class: "downloads" }, parentBtn,
        h("a", { href: `/api/jobs/${job.id}/arrangement.json`, download: "" }, "編曲データ JSON"))),
    arr.summary ? h("p", { class: "summary-text" }, arr.summary) : null,
    reqBits.length ? h("p", { class: "hint" }, reqBits.join(" ／ ")) : null,
    arr.warnings && arr.warnings.length
      ? h("ul", { class: "warnings" }, arr.warnings.map((w) => h("li", {}, w))) : null,
    h("div", { class: "usage" }, [
      arr.model ? `モデル: ${arr.model}` : null,
      usage.length ? `トークン: ${usage.join(" / ")}` : null,
      arr.attempts > 1 ? `自動修正を含め ${arr.attempts} 回呼び出し` : null,
    ].filter(Boolean).join("　"))
  );
  show(sec);
}

// ---------------------------------------------------------------------------- parts editor
function setupParts() {
  const tr = $("#sc-transpose");
  for (let s = -12; s <= 12; s++) {
    tr.append(h("option", { value: s, selected: s === 0 }, s === 0 ? "そのまま" : `${s > 0 ? "+" : ""}${s} 半音`));
  }
  const diff = $("#sc-difficulty");
  for (const k of [1, 2, 3, 4, 5]) diff.append(h("option", { value: k }, `${k} ${diffLabel(k)}`));
  $("#show-all-parts").addEventListener("change", renderParts);
  $("#btn-add-part").addEventListener("click", addPart);
  $("#btn-build").addEventListener("click", () => buildScore(false));
}

function sourcesFor(instrumentId, notation) {
  if (notation === "chords") return state.job.sources.filter((s) => s.kind === "chords");
  const drums = instrumentId === "drums";
  return state.job.sources.filter((s) => s.kind !== "chords" && (s.kind === "drums") === drums);
}

function fixSource(p) {
  const ok = sourcesFor(p.instrument, p.notation);
  if (!ok.some((s) => s.name === p.source) && ok[0]) p.source = ok[0].name;
}

function instrumentOptions() {
  const groups = {};
  for (const inst of state.info.instruments) {
    (groups[inst.family] = groups[inst.family] || []).push({ value: inst.id, label: inst.name });
  }
  return Object.entries(groups).map(([fam, options]) => ({ group: FAMILY_LABELS[fam] || fam, options }));
}

function nextPartId() {
  let n = state.parts.length + 1;
  while (state.parts.some((p) => p.id === `p${n}`)) n++;
  return `p${n}`;
}

function addPart() {
  const src = sourcesFor("piano", "grand")[0] || state.job.sources[0];
  if (!src) return;
  const instrument = src.kind === "drums" ? "drums" : "piano";
  const inst = instById(instrument);
  const notation = src.kind === "chords" ? "chords" : inst.default_notation;
  state.parts.push({
    id: nextPartId(), source: src.name, instrument, notation, name: "", tuning: null, capo: 0,
    octave_shift: 0, transpose: 0, difficulty: 3, enabled: true, as_written: false, lower_source: null,
    recommended: true, reason: "追加したパート",
  });
  renderParts();
}

function changeInstrument(p, id) {
  const inst = instById(id);
  p.instrument = id;
  // a new instrument starts with its usual notation (a chord chart stays a chord chart where possible)
  if (!(p.notation === "chords" && inst.notations.includes("chords"))) p.notation = inst.default_notation;
  if (p.notation !== "grand") p.lower_source = null;
  if (!inst.fretted) { p.tuning = null; p.capo = 0; }
  else if (p.tuning && !inst.tunings.some((t) => t.id === p.tuning)) p.tuning = null;
  fixSource(p);
}

function changeNotation(p, notation) {
  p.notation = notation;
  if (notation !== "grand") p.lower_source = null;
  fixSource(p);
}

function renderParts() {
  const tbody = $("#parts-table tbody");
  const showAll = $("#show-all-parts").checked;
  const hidden = state.parts.filter((p) => !p.enabled && !p.recommended).length;
  $("#show-all-parts").parentElement.classList.toggle("hidden", hidden === 0 && !showAll);
  tbody.replaceChildren();
  const diffOptions = [1, 2, 3, 4, 5].map((k) => ({ value: k, label: `${k} ${diffLabel(k)}` }));
  state.parts.forEach((p, idx) => {
    if (!showAll && !p.enabled && !p.recommended) return;
    const inst = instById(p.instrument) || state.info.instruments[0];
    const tr = h("tr", { class: p.enabled ? "" : "off" });
    const check = h("input", { type: "checkbox", checked: p.enabled, "aria-label": "このパートを作る" });
    check.addEventListener("change", () => { p.enabled = check.checked; tr.classList.toggle("off", !p.enabled); });
    const name = h("input", { value: p.name || "", placeholder: inst.name, maxlength: "60" });
    name.addEventListener("input", () => { p.name = name.value; });
    const srcOpts = sourcesFor(p.instrument, p.notation).map((s) => ({
      value: s.name, label: s.kind === "chords" ? s.label : `${s.label}（${KIND_LABELS[s.kind] || s.kind}）` }));
    const source = selectEl(srcOpts, p.source, (v) => { p.source = v; });
    const instSel = selectEl(instrumentOptions(), p.instrument, (v) => { changeInstrument(p, v); renderParts(); });
    const notations = inst.notations.filter((n) => n !== "chords" || state.job.analysis.has_chords);
    const notation = selectEl(notations.map((n) => ({ value: n, label: inst.notation_labels[n] || n })), p.notation,
      (v) => { changeNotation(p, v); renderParts(); });
    const difficulty = selectEl(diffOptions, p.difficulty, (v) => { p.difficulty = Number(v); });
    let tuning = "—";
    let capo = "—";
    if (inst.fretted) {
      tuning = selectEl(inst.tunings.map((t) => ({ value: t.id, label: `${t.name}（${t.label}）` })),
        p.tuning || inst.tunings[0].id, (v) => { p.tuning = v === inst.tunings[0].id ? null : v; });
      capo = h("input", { type: "number", class: "num", min: "0", max: "12", value: p.capo || 0 });
      capo.addEventListener("input", () => { p.capo = Math.max(0, Math.min(12, Number(capo.value) || 0)); });
    }
    // octave_shift is in semitones (a multiple of 12)
    const octave = selectEl([-2, -1, 0, 1, 2].map((o) => ({ value: o, label: o === 0 ? "0" : `${o > 0 ? "+" : ""}${o}` })),
      Math.round((p.octave_shift || 0) / 12), (v) => { p.octave_shift = 12 * Number(v); });
    const transpose = h("input", { type: "number", class: "num", min: "-12", max: "12", value: p.transpose || 0 });
    transpose.addEventListener("input", () => { p.transpose = Math.max(-12, Math.min(12, Number(transpose.value) || 0)); });
    const remove = h("button", { type: "button", class: "ghost icon", "aria-label": "削除",
      onclick: () => { state.parts.splice(idx, 1); renderParts(); } }, "×");
    const reason = p.as_written ? "Claude の編曲（書かれた音のまま）" : p.reason;
    tr.append(
      h("td", {}, check),
      h("td", { class: "name" }, name, reason ? h("span", { class: "reason", title: reason }, reason) : null),
      h("td", { class: "sel" }, source),
      h("td", { class: "sel" }, instSel),
      h("td", { class: "sel" }, notation),
      h("td", {}, difficulty),
      h("td", { class: "sel" }, tuning),
      h("td", {}, capo),
      h("td", {}, octave),
      h("td", {}, transpose),
      h("td", {}, remove));
    tbody.append(tr);
  });
}

const PART_FIELDS = ["id", "source", "instrument", "notation", "name", "tuning", "capo", "octave_shift", "transpose",
  "difficulty", "enabled", "as_written", "lower_source"];

async function buildScore(auto) {
  const job = state.job;
  const err = $("#parts-error");
  err.textContent = "";
  const parts = state.parts.filter((p) => p.enabled)
    .map((p) => Object.fromEntries(PART_FIELDS.map((k) => [k, p[k] ?? null])))
    .map((p) => ({ ...p, name: p.name || "", capo: p.capo || 0, octave_shift: p.octave_shift || 0,
      transpose: p.transpose || 0, difficulty: p.difficulty || 3, as_written: !!p.as_written }));
  if (!parts.length) { err.textContent = "作成するパートにチェックを入れてください"; return; }
  const diff = $("#sc-difficulty").value;
  const body = {
    parts, title: $("#sc-title").value, composer: $("#sc-composer").value, arranger: $("#sc-arranger").value,
    transpose: Number($("#sc-transpose").value), difficulty: diff ? Number(diff) : null,
    chord_symbols: $("#sc-chords").value, chord_diagrams: $("#sc-diagrams").checked, auto_capo: $("#sc-autocapo").checked,
  };
  const btn = $("#btn-build");
  btn.disabled = true;
  btn.textContent = "作成中…";
  try {
    const score = await api(`/api/jobs/${job.id}/scores`, { method: "POST", body });
    if (!state.job || state.job.id !== job.id) return;
    state.builtFor = job.id;
    state.score = score;
    renderScore(score);
    if (!auto) $("#sec-score").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    err.textContent = e.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "楽譜を作成";
  }
}

// ---------------------------------------------------------------------------- score preview
function setupScore() {
  $("#zoom-in").addEventListener("click", () => setZoom(state.zoom + 0.1));
  $("#zoom-out").addEventListener("click", () => setZoom(state.zoom - 0.1));
}

function setZoom(z) {
  state.zoom = Math.max(0.4, Math.min(2.0, Math.round(z * 10) / 10));
  $("#zoom-label").textContent = `${Math.round(state.zoom * 100)}%`;
  if (state.osmd && state.score) {
    state.osmd.zoom = state.zoom;
    try { state.osmd.render(); } catch (e) { /* ignore */ }
  }
}

const NOTATION_SHORT = { staff: "五線譜", tab: "TAB", staff_tab: "五線譜＋TAB", grand: "大譜表", percussion: "ドラム譜", chords: "コード譜" };

function renderScore(score) {
  show("#sec-score");
  $("#score-title").textContent = score.title;
  $("#score-meta").textContent = `${score.key}・${score.time_signature}・♩ = ${score.tempo}・${score.measures} 小節`;
  const labels = { musicxml: "MusicXML", mxl: "MXL（圧縮）", mid: "MIDI", json: "JSON" };
  $("#score-downloads").replaceChildren(...Object.entries(score.downloads).map(([fmt, url]) =>
    h("a", { href: url, download: "", class: fmt === "musicxml" ? "main" : "" }, labels[fmt] || fmt)));
  $("#score-parts").replaceChildren(...score.parts.map((p) => h("span", { class: "chip" },
    h("strong", {}, p.name),
    h("span", { class: "muted" }, `${NOTATION_SHORT[p.notation] || p.notation}・難易度 ${p.difficulty ?? "—"}`
      + (p.capo ? `・カポ ${p.capo}` : "")))));
  const warnings = [...score.warnings, ...score.parts.flatMap((p) => p.warnings.map((w) => `${p.name}: ${w}`))];
  const ul = $("#score-warnings");
  ul.replaceChildren(...warnings.map((w) => h("li", {}, w)));
  show(ul, warnings.length > 0);
  renderPreview(score.musicxml);
}

async function renderPreview(xml) {
  const box = $("#osmd");
  const status = $("#preview-status");
  if (!state.info.preview) {
    box.replaceChildren(h("div", { class: "fallback" }, "プレビューは無効になっています。MusicXML をダウンロードして MuseScore などで開いてください。"));
    status.textContent = "";
    return;
  }
  if (!window.opensheetmusicdisplay) {
    box.replaceChildren(h("div", { class: "fallback" },
      "楽譜プレビュー用のライブラリ（OpenSheetMusicDisplay）を読み込めませんでした。",
      h("br"), "インターネットに接続していない場合は、MusicXML をダウンロードして MuseScore などで開いてください。"));
    status.textContent = "";
    return;
  }
  status.textContent = "プレビューを描画しています…";
  try {
    if (!state.osmd) {
      box.replaceChildren();
      state.osmd = new window.opensheetmusicdisplay.OpenSheetMusicDisplay(box, {
        autoResize: true, backend: "svg", drawTitle: true, drawComposer: true, drawCredits: true, drawPartNames: true,
      });
    }
    await state.osmd.load(xml);
    state.osmd.zoom = state.zoom;
    state.osmd.render();
    status.textContent = "プレビュー（OpenSheetMusicDisplay）。印刷や編集はダウンロードしたファイルで行えます。";
  } catch (e) {
    state.osmd = null;
    box.replaceChildren(h("div", { class: "fallback" }, `プレビューを表示できませんでした（${e.message || e}）。`
      + "MusicXML をダウンロードして MuseScore などで開いてください。"));
    status.textContent = "";
  }
}

// ---------------------------------------------------------------------------- Claude arrangement
function setupArrange() {
  const c = state.info.claude;
  $("#claude-model").textContent = c.model;
  const chips = $("#ar-instruments");
  for (const inst of state.info.instruments) {
    const cb = h("input", { type: "checkbox", value: inst.id });
    const chip = h("label", { class: "chip" }, cb, inst.name);
    cb.addEventListener("change", () => chip.classList.toggle("on", cb.checked));
    chips.append(chip);
  }
  const diff = $("#ar-difficulty");
  for (const k of [1, 2, 3, 4, 5]) diff.append(h("option", { value: k, selected: k === 3 }, `${k} ${diffLabel(k)}`));
  const updateDiff = () => { $("#ar-difficulty-text").textContent = (state.info.difficulty[diff.value] || {}).text || ""; };
  diff.addEventListener("change", updateDiff);
  updateDiff();
  const ta = $("#ar-instruction");
  ta.addEventListener("input", () => { $("#instr-count").textContent = `${ta.value.length} / 2000`; });
  $("#btn-prompt").addEventListener("click", showPrompt);
  $("#btn-arrange").addEventListener("click", startArrangement);

  const status = $("#claude-status");
  if (!c.sdk) {
    status.replaceChildren("Claude と連携するには anthropic パッケージが必要です: ", h("code", {}, "pip install anthropic"),
      "（インストール後にサーバーを再起動してください）");
    show(status);
    $("#btn-arrange").disabled = true;
  } else if (!c.api_key_env) {
    status.replaceChildren("環境変数 ", h("code", {}, "ANTHROPIC_API_KEY"), " が見つかりません。",
      h("code", {}, "ant auth login"), " で認証済みならそのまま使えます。まだの場合は、サーバーを起動するターミナルで設定してください"
      + "（API キーをこの画面に入力する必要はありません）。");
    show(status);
  }
}

function arrangeBody() {
  const m = $("#ar-measures").value.trim();
  return {
    instruction: $("#ar-instruction").value.trim(),
    instruments: $$("#ar-instruments input:checked").map((x) => x.value),
    difficulty: Number($("#ar-difficulty").value),
    style: $("#ar-style").value.trim(),
    max_measures: m ? Number(m) : null,
    effort: $("#ar-effort").value,
    max_repairs: Number($("#ar-repairs").value),
  };
}

function renderArrangeCard(job) {
  const sec = $("#sec-arrange");
  $("h2", sec).textContent = job.kind === "arrangement" ? "この編曲をもとに Claude でアレンジ" : "Claude でアレンジ";
  $("#ar-measures").placeholder = `全体（${job.analysis.measures} 小節）`;
  $("#arrange-error").textContent = "";
  show(sec);
}

async function showPrompt() {
  const err = $("#arrange-error");
  err.textContent = "";
  try {
    const p = await api(`/api/jobs/${state.job.id}/arrange/prompt`, { method: "POST", body: arrangeBody() });
    await openDialog("Claude に送信する内容（プレビュー）", [
      h("p", { class: "hint" }, `これはプレビューです。API は呼び出していません。合計 ${fmtInt(p.system.length + p.user.length)} 文字`
        + "（システムプロンプトはキャッシュされ、2 回目以降は安くなります）。"),
      h("h3", {}, "依頼内容と曲のデータ"), h("pre", { class: "prompt" }, p.user),
      h("details", {}, h("summary", {}, "システムプロンプト（編曲のルール）"), h("pre", { class: "prompt" }, p.system)),
    ], [{ label: "閉じる", value: "close", primary: true }]);
  } catch (e) {
    err.textContent = e.message;
  }
}

async function startArrangement() {
  const err = $("#arrange-error");
  err.textContent = "";
  const body = arrangeBody();
  const c = state.info.claude;
  const ok = await openDialog("Claude API を呼び出します", [
    h("p", {}, `モデル ${c.model}（考える深さ: ${body.effort}）に編曲を依頼します。`
      + "お使いの Anthropic アカウントに利用料金が発生します。"),
    h("p", { class: "hint" }, body.max_repairs
      ? `出力に誤りがあった場合は、修正のため最大 ${body.max_repairs} 回まで追加で呼び出します。`
      : "自動修正は行いません。"),
    h("p", { class: "hint" }, "送信するのは解析した音符・コードの情報と指示だけです（音声ファイルやファイルの場所は送りません）。"),
  ], [{ label: "キャンセル", value: false }, { label: "依頼する", value: true, primary: true }]);
  if (!ok) return;
  const btn = $("#btn-arrange");
  btn.disabled = true;
  try {
    const job = await api(`/api/jobs/${state.job.id}/arrange`, { method: "POST", body });
    location.hash = `#/job/${job.id}`;
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (e) {
    err.textContent = e.message;
  } finally {
    btn.disabled = !state.info.claude.sdk;
  }
}

// ---------------------------------------------------------------------------- history
function setupHistory() {
  $("#btn-history").addEventListener("click", async () => { await renderHistory(); show("#history"); });
  $("#history-close").addEventListener("click", () => show("#history", false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") show("#history", false); });
}

function jobItem(j, onOpen) {
  const badge = j.status === "done" ? "badge ok" : (j.status === "error" ? "badge err" : "badge gray");
  return h("button", { type: "button", class: "job-item", onclick: onOpen },
    h("span", { class: j.kind === "arrangement" ? "badge" : "badge gray" }, j.kind === "arrangement" ? "アレンジ" : "解析"),
    h("span", { class: "title", title: j.title }, j.title),
    j.status !== "done" ? h("span", { class: badge }, STATUS_LABELS[j.status] || j.status) : null,
    h("span", { class: "time" }, ago(j.created)));
}

async function renderHistory() {
  const list = $("#history-list");
  let jobs = [];
  try { jobs = await api("/api/jobs"); } catch (e) { list.replaceChildren(h("p", { class: "error" }, e.message)); return; }
  if (!jobs.length) { list.replaceChildren(h("p", { class: "hint" }, "まだジョブはありません。")); return; }
  list.replaceChildren(...jobs.map((j) => h("div", { class: "job-row" },
    jobItem(j, () => { show("#history", false); location.hash = `#/job/${j.id}`; }),
    h("button", { type: "button", class: "ghost icon danger", "aria-label": "削除", title: "削除",
      onclick: async () => {
        const yes = await openDialog("ジョブを削除", [h("p", {}, `「${j.title}」を削除します。作成した楽譜のダウンロードもできなくなります。`)],
          [{ label: "キャンセル", value: false }, { label: "削除する", value: true, primary: true }]);
        if (!yes) return;
        try {
          await api(`/api/jobs/${j.id}`, { method: "DELETE" });
          if (state.job && state.job.id === j.id) location.hash = "";
          renderHistory();
          renderRecent();
        } catch (e) { toast(e.message); }
      } }, "×"))));
}

async function renderRecent() {
  const box = $("#recent");
  let jobs = [];
  try { jobs = await api("/api/jobs"); } catch (e) { box.replaceChildren(); return; }
  if (!jobs.length) { box.replaceChildren(); return; }
  box.replaceChildren(h("h3", {}, "最近のジョブ"),
    h("div", { class: "job-list" }, jobs.slice(0, 5).map((j) => jobItem(j, () => { location.hash = `#/job/${j.id}`; }))));
}

document.addEventListener("DOMContentLoaded", init);
