/* Music Score Maker — score editor (a piano roll over the built score).
 *
 * Every change is an operation (msm/score/edit.py). The editor keeps the whole list since the
 * score was built and sends it to the server, whose answer — the edited score — is what the roll
 * draws: the server snaps notes to the notation grid, fingers new TAB notes and keeps voices
 * valid. While a request is on its way, the roll shows the change at once (a local preview).
 * Undo / redo drop or restore whole gestures (a drag of three notes is one step).
 *
 * "Claude に頼む" (options.assist): an instruction in words goes to the server with the edit list;
 * Claude's answer comes back as a list of changes (each with its edit operations). The user picks
 * the ones to keep and they are added as one gesture, so a single undo takes them back.
 */
(function (global) {
  "use strict";

  const SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const FLATS = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"];
  const BLACK = new Set([1, 3, 6, 8, 10]);
  const DRUM_LABELS = {
    crash: "クラッシュ", ride: "ライド", hihat_open: "オープンHH", hihat: "ハイハット", tom_high: "ハイタム",
    tom_mid: "ミッドタム", snare: "スネア", tom_low: "フロアタム", kick: "バスドラム",
  };
  const DRUM_ROWS = ["crash", "ride", "hihat_open", "hihat", "tom_high", "tom_mid", "snare", "tom_low", "kick"];
  const KEY_NAMES = ["C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F"];
  const ZOOMS = [1.5, 2, 3, 4, 6, 8, 12];  // pixels per tick (12 ticks = a quarter note)
  const GUTTER = 64;
  const RULER = 18;
  const CHORD_LANE = 22;
  const HEAD = RULER + CHORD_LANE;
  const EDGE = 6;  // px at a note's right end that resize it
  const EFFORTS = [{ value: "low", label: "速い" }, { value: "medium", label: "ふつう" }, { value: "high", label: "じっくり" }];
  const ASSIST_EXAMPLES = "例: 9〜16 小節のメロディを弾きやすく／ベースを 8 分音符で刻むように／Am のところを Am7 に／"
    + "8 小節目のドラムにフィルインを入れて";

  function noteName(p, flats) {
    return (flats ? FLATS : SHARPS)[((p % 12) + 12) % 12] + (Math.floor(p / 12) - 1);
  }

  /** Grid steps (ticks) a meter offers: 16ths, 8ths, beats (+ triplet 8ths in simple meters). */
  function gridOptions(m) {
    const out = [{ value: 3, label: "16分" }, { value: 6, label: "8分" }];
    if (m.triplets) out.push({ value: 4, label: "3連8分" });
    out.push({ value: m.ticks_per_beat, label: m.compound ? "付点4分（1拍）" : "4分（1拍）" });
    return out.filter((o, i, a) => a.findIndex((x) => x.value === o.value) === i);
  }

  function lengthOptions(m) {
    const out = [
      { value: 3, label: "16分音符" }, { value: 6, label: "8分音符" }, { value: 9, label: "付点8分音符" },
      { value: 12, label: "4分音符" }, { value: 18, label: "付点4分音符" }, { value: 24, label: "2分音符" },
      { value: 36, label: "付点2分音符" }, { value: 48, label: "全音符" },
    ];
    if (m.triplets) out.push({ value: 4, label: "3連8分音符" }, { value: 8, label: "3連4分音符" });
    return out;
  }

  function lengthLabel(m, dur) {
    const o = lengthOptions(m).find((x) => x.value === dur);
    return o ? o.label : `${dur / 12} 拍分`;
  }

  function where(m, tick) {
    const bar = Math.floor(tick / m.ticks_per_bar) + 1;
    const beat = 1 + (tick % m.ticks_per_bar) / m.ticks_per_beat;
    return `${bar} 小節 ${Math.round(beat * 100) / 100} 拍目`;
  }

  /** The notes of a voice, one per pitch (or drum). */
  function notesOf(part, voice) {
    const out = [];
    if (!voice) return out;
    for (const ev of voice.events) {
      const [tick, dur, items, vel, frets] = ev;
      items.forEach((it, i) => {
        const n = { voice: voice.number, tick, dur, vel, chord: items.length };
        if (part.percussion) n.drum = it; else { n.pitch = it; n.fret = frets ? frets[i] : null; }
        n.key = `${voice.number}:${tick}:${it}`;
        out.push(n);
      });
    }
    return out;
  }

  /** The roll's preview of an operation before the server answers (no grid snapping or fingering). */
  function localApply(model, op) {
    const part = model.parts.find((p) => p.id === op.part);
    if (!part) return;
    const voiceOf = (n) => part.voices.find((v) => v.number === (n == null ? (op.drum === "kick" ? 2 : part.voices[0].number) : n));
    const item = part.percussion ? op.drum : op.pitch;
    const remove = (v, tick, it) => {
      const i = v.events.findIndex((e) => e[0] === tick && (it == null || e[2].includes(it)));
      if (i < 0) return null;
      const e = v.events[i];
      if (it != null && e[2].length > 1) {
        const k = e[2].indexOf(it);
        e[2] = e[2].filter((_, j) => j !== k);
        if (e[4]) e[4] = e[4].filter((_, j) => j !== k);
      } else v.events.splice(i, 1);
      return e;
    };
    const insert = (v, tick, dur, it, vel) => {
      const same = v.events.find((e) => e[0] === tick);
      if (same) {
        if (!same[2].includes(it)) { same[2] = [...same[2], it].sort(); if (same[4]) same[4] = [...same[4], null]; }
        return;
      }
      for (const e of v.events) if (e[0] < tick && tick < e[0] + e[1]) e[1] = tick - e[0];
      const next = v.events.filter((e) => e[0] > tick).reduce((a, e) => Math.min(a, e[0]), Infinity);
      v.events.push([tick, Math.max(1, Math.min(dur, next - tick)), [it], vel, part.fretted ? [null] : null]);
      v.events.sort((a, b) => a[0] - b[0]);
    };
    if (op.op === "add_note") {
      const v = voiceOf(op.voice);
      if (v) insert(v, op.tick, op.dur, item, op.velocity || 80);
    } else if (op.op === "delete_note") {
      const v = voiceOf(op.voice);
      if (v) remove(v, op.tick, item);
    } else if (op.op === "update_note") {
      const v = voiceOf(op.voice);
      if (!v) return;
      const e = v.events.find((x) => x[0] === op.tick && x[2].includes(item));
      if (!e) return;
      const toTick = op.to_tick ?? op.tick;
      const toVoice = op.to_voice != null ? voiceOf(op.to_voice) : v;
      const toItem = part.percussion ? (op.to_drum ?? op.drum) : (op.to_pitch ?? op.pitch);
      if (toTick === op.tick && toVoice === v) {
        if (toItem !== item) {
          const k = e[2].indexOf(item);
          e[2] = e[2].map((x, j) => (j === k ? toItem : x));
          if (e[4]) e[4] = e[4].map((x, j) => (j === k ? null : x));
        }
        if (op.dur != null) e[1] = op.dur;
        if (op.velocity != null) e[3] = op.velocity;
      } else if (toVoice) {
        const dur = op.dur ?? e[1];
        const vel = op.velocity ?? e[3];
        remove(v, op.tick, item);
        insert(toVoice, toTick, dur, toItem, vel);
      }
    }
  }

  /** The edit operations of the changes the user kept (in Claude's order; refused changes have none). */
  function proposalOps(changes, checked) {
    const out = [];
    (changes || []).forEach((c, i) => { if (c.applied && checked.has(i)) out.push(...(c.ops || [])); });
    return out;
  }

  /** Bars [first, last] the notes cover (1-based). */
  function barsOf(m, notes) {
    if (!notes.length) return null;
    const first = Math.min(...notes.map((n) => n.tick));
    const last = Math.max(...notes.map((n) => n.tick));
    return [Math.floor(first / m.ticks_per_bar) + 1, Math.floor(last / m.ticks_per_bar) + 1];
  }

  // ------------------------------------------------------------------------- sound check
  let audio = null;
  function blip(pitch, drum) {
    try { audio = audio || new (global.AudioContext || global.webkitAudioContext)(); } catch (e) { return; }
    if (audio.state === "suspended") audio.resume();
    const t = audio.currentTime + 0.01;
    const g = audio.createGain();
    g.connect(audio.destination);
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(drum ? 0.35 : 0.2, t + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, t + (drum ? 0.18 : 0.45));
    if (drum) {
      const buf = audio.createBuffer(1, Math.floor(audio.sampleRate * 0.2), audio.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
      const src = audio.createBufferSource();
      const f = audio.createBiquadFilter();
      f.type = drum === "kick" ? "lowpass" : drum.startsWith("tom") || drum === "snare" ? "bandpass" : "highpass";
      f.frequency.value = drum === "kick" ? 120 : drum.startsWith("tom") ? 220 : drum === "snare" ? 1800 : 7000;
      src.buffer = buf;
      src.connect(f);
      f.connect(g);
      src.start(t);
      return;
    }
    const o = audio.createOscillator();
    o.type = "triangle";
    o.frequency.value = 440 * Math.pow(2, (pitch - 69) / 12);
    o.connect(g);
    o.start(t);
    o.stop(t + 0.5);
  }

  // ------------------------------------------------------------------------- DOM helper
  function el(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v == null || v === false) continue;
      if (k === "class") e.className = v;
      else if (k === "text") e.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
      else if (k === "value") e.value = v;
      else if (k === "checked" || k === "disabled" || k === "selected") e[k] = true;
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat(Infinity)) {
      if (c == null || c === false) continue;
      e.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return e;
  }

  function select(options, value, onchange, props) {
    const s = el("select", props);
    for (const o of options) s.append(el("option", { value: String(o.value), selected: String(o.value) === String(value) }, o.label));
    s.addEventListener("change", () => onchange(s.value));
    return s;
  }

  // ------------------------------------------------------------------------- editor
  class Editor {
    /**
     * options.model: the server's editor view; options.apply(ops) -> Promise<view> (throws on a rejected edit);
     * options.onChange(view): the accepted server view (re-render the score); options.ops: edits to start from.
     * options.assist (optional, "Claude に頼む"): { access: {ok, text}, cost, maxBars, start(body) -> Promise<task>,
     * poll(id) -> Promise<task>, cancel(id) -> Promise<task> } (a task: {id, state, message, error, proposal}).
     */
    constructor(root, options) {
      this.root = root;
      this.opts = options;
      this.model = options.model;
      this.confirmed = { ops: (options.ops || []).slice(), model: options.model };
      this.ops = (options.ops || []).slice();
      this.groups = this.ops.length ? [this.ops.length] : [];
      this.redoStack = [];
      this.zoom = 3;
      this.sound = true;
      this.selected = new Set();
      this.drag = null;
      this.inflight = false;
      this.dirty = false;
      this.message = "";
      this.error = "";
      this.destroyed = false;
      this.assistOpen = false;
      this.assistState = { instruction: "", part: "", from: "", to: "", effort: "medium", task: null, proposal: null,
        checked: new Set(), sentOps: null, error: "", notice: "" };
      const parts = this.editableParts();
      this.partId = parts.length ? parts[0].id : null;
      this.voiceNumber = parts.length ? parts[0].voices[0].number : null;
      this.grid = 3;
      this.length = Math.min(12, this.model.ticks_per_beat);
      this.build();
      this.refresh(true);
    }

    editableParts() { return this.model.parts.filter((p) => !p.chart && p.voices.length); }
    part() { return this.model.parts.find((p) => p.id === this.partId) || null; }
    voice() { const p = this.part(); return p ? p.voices.find((v) => v.number === this.voiceNumber) || p.voices[0] : null; }
    /** The notes being edited: the chosen voice (every voice of a drum part: kick = feet, the rest = hands). */
    notes() {
      const p = this.part();
      if (!p) return [];
      return p.percussion ? p.voices.flatMap((v) => notesOf(p, v)) : notesOf(p, this.voice());
    }

    drumVoice(drum) {
      const p = this.part();
      const want = drum === "kick" ? 2 : 1;
      return (p.voices.find((v) => v.number === want) || p.voices[0]).number;
    }

    span(n) { return n.drum != null ? Math.min(n.dur, 3) : n.dur; }  // drum hits are drawn short

    // -- layout ----------------------------------------------------------------
    build() {
      this.root.classList.add("score-editor");
      this.toolbar = el("div", { class: "ed-row ed-toolbar" });
      this.assistBox = el("div", { class: "ed-assist", hidden: true, role: "region", "aria-label": "Claude に頼む" });
      this.songRow = el("div", { class: "ed-row ed-song" });
      this.scroller = el("div", { class: "ed-roll", tabindex: "0", "aria-label": "ピアノロール（音符の編集）" });
      this.spacer = el("div", { class: "ed-spacer" });
      this.canvas = el("canvas", { class: "ed-canvas" });
      this.scroller.append(this.spacer, this.canvas);
      this.inspector = el("div", { class: "ed-row ed-inspector" });
      this.status = el("div", { class: "ed-status", role: "status" });
      this.help = el("p", { class: "hint ed-help" },
        "ダブルクリックで音符を追加・ドラッグで移動・右端のドラッグで長さを変更・Delete で削除。",
        "↑↓ で半音（Shift でオクターブ）、←→ でグリッド分移動、Ctrl+Z / Ctrl+Y で元に戻す / やり直し。",
        "上の「コード」欄をクリックするとコードを変更できます。編集は MusicXML・MIDI・JSON のダウンロードにも反映されます。");
      this.root.replaceChildren(this.toolbar, this.assistBox, this.songRow, this.scroller, this.inspector, this.status,
        this.help);

      this.scroller.addEventListener("scroll", () => this.draw());
      this.canvas.addEventListener("pointerdown", (e) => this.onDown(e));
      this.canvas.addEventListener("pointermove", (e) => this.onMove(e));
      this.canvas.addEventListener("pointerup", (e) => this.onUp(e));
      this.canvas.addEventListener("pointercancel", () => { this.drag = null; this.draw(); });
      this.canvas.addEventListener("dblclick", (e) => this.onDouble(e));
      this.scroller.addEventListener("keydown", (e) => this.onKey(e));
      this.resizeObserver = new ResizeObserver(() => this.draw());
      this.resizeObserver.observe(this.scroller);
    }

    refresh(recenter) {
      this.renderToolbar();
      this.renderSong();
      this.layout();
      if (recenter) this.center();
      this.renderInspector();
      this.renderStatus();
      this.draw();
    }

    renderToolbar() {
      const parts = this.editableParts();
      const p = this.part();
      const kids = [];
      if (parts.length) {
        kids.push(el("label", {}, "パート ", select(parts.map((x) => ({ value: x.id, label: x.name })), this.partId, (v) => {
          this.partId = v;
          this.voiceNumber = this.part().voices[0].number;
          this.selected.clear();
          this.refresh(true);
        })));
        if (p && p.voices.length > 1 && !p.percussion) {
          kids.push(el("label", {}, "声部 ", select(p.voices.map((v) => ({ value: v.number, label: v.label })), this.voiceNumber, (v) => {
            this.voiceNumber = Number(v);
            this.selected.clear();
            this.refresh(true);
          })));
        }
        kids.push(el("label", {}, "グリッド ", select(gridOptions(this.model), this.grid, (v) => { this.grid = Number(v); this.draw(); })));
        kids.push(el("label", {}, "追加する長さ ", select(lengthOptions(this.model), this.length, (v) => { this.length = Number(v); })));
      } else {
        kids.push(el("span", { class: "muted" }, "音符を編集できるパートがありません（コードは下の「コード」欄で変更できます）"));
      }
      kids.push(el("span", { class: "ed-zoom" },
        el("button", { type: "button", class: "ghost icon", "aria-label": "横に縮小", onclick: () => this.setZoom(-1) }, "−"),
        el("span", {}, "横幅"),
        el("button", { type: "button", class: "ghost icon", "aria-label": "横に拡大", onclick: () => this.setZoom(1) }, "＋")));
      const sound = el("input", { type: "checkbox", checked: this.sound });
      sound.addEventListener("change", () => { this.sound = sound.checked; });
      kids.push(el("label", { class: "ed-sound" }, sound, "音を確認"));
      if (this.opts.assist) {
        kids.push(el("button", { type: "button", class: this.assistOpen ? "ghost ed-assist-toggle on" : "ghost ed-assist-toggle",
          "aria-expanded": String(this.assistOpen), onclick: () => this.toggleAssist() }, "✨ Claude に頼む"));
      }
      kids.push(el("span", { class: "ed-spacer-flex" }));
      kids.push(el("button", { type: "button", class: "ghost", disabled: !this.groups.length, onclick: () => this.undo(),
        title: "元に戻す（Ctrl+Z）" }, "↶ 元に戻す"));
      kids.push(el("button", { type: "button", class: "ghost", disabled: !this.redoStack.length, onclick: () => this.redo(),
        title: "やり直す（Ctrl+Y）" }, "↷ やり直す"));
      kids.push(el("button", { type: "button", class: "ghost", disabled: !this.ops.length, onclick: () => this.reset() },
        "編集をすべて取り消す"));
      this.toolbar.replaceChildren(...kids);
    }

    renderSong() {
      const m = this.model;
      const title = el("input", { value: m.title, maxlength: "200", class: "ed-title" });
      title.addEventListener("change", () => {
        const v = title.value.trim();
        if (v && v !== m.title) this.commit([{ op: "set_meta", title: v }]);
      });
      const tempo = el("input", { type: "number", min: "20", max: "400", step: "1", value: String(Math.round(m.tempo * 10) / 10), class: "ed-tempo" });
      tempo.addEventListener("change", () => {
        const v = Number(tempo.value);
        if (v >= 20 && v <= 400 && Math.abs(v - m.tempo) > 1e-6) this.commit([{ op: "set_meta", tempo: v }]);
      });
      const keys = [];
      for (const k of KEY_NAMES) keys.push({ value: k, label: `${k.replace("b", "♭")} 長調` });
      for (const k of KEY_NAMES) keys.push({ value: `${k}m`, label: `${k.replace("b", "♭")} 短調` });
      const cur = keys.find((k) => k.value === this.keyValue()) ? this.keyValue() : "";
      const key = select([{ value: "", label: m.key.japanese || m.key.name }].filter(() => !cur).concat(keys), cur, (v) => {
        if (v) this.commit([{ op: "set_key", key: v }]);
      });
      const kids = [
        el("label", {}, "タイトル ", title),
        el("label", {}, "テンポ ♩= ", tempo),
        el("label", {}, "調 ", key),
      ];
      const p = this.part();
      if (p) {
        const name = el("input", { value: p.name, maxlength: "60", class: "ed-name" });
        name.addEventListener("change", () => {
          const v = name.value.trim();
          if (v && v !== p.name) this.commit([{ op: "rename_part", part: p.id, name: v }]);
        });
        kids.push(el("label", {}, "パート名 ", name));
      }
      this.songRow.replaceChildren(...kids);
    }

    keyValue() {
      const k = this.model.key;
      const names = { 0: "C", 7: "G", 2: "D", 9: "A", 4: "E", 11: "B", 6: "F#", 1: "Db", 8: "Ab", 3: "Eb", 10: "Bb", 5: "F" };
      return names[k.tonic] + (k.mode === "minor" ? "m" : "");
    }

    renderInspector() {
      const sel = this.selectedNotes();
      const p = this.part();
      const m = this.model;
      if (!p || !sel.length) {
        this.inspector.replaceChildren(el("span", { class: "muted" }, p
          ? `${p.percussion ? "ドラム" : this.voice() ? this.voice().label : ""}：音符をクリックすると、ここで${p.percussion ? "長さ・強さ" : "高さ・長さ・強さ"}${p.fretted ? "・弦" : ""}を変えられます`
          : ""));
        return;
      }
      if (sel.length > 1) {
        this.inspector.replaceChildren(
          el("strong", {}, `${sel.length} 個の音符を選択中`),
          p.percussion ? null : el("button", { type: "button", class: "ghost", onclick: () => this.nudge(0, 1) }, "半音上げる"),
          p.percussion ? null : el("button", { type: "button", class: "ghost", onclick: () => this.nudge(0, -1) }, "半音下げる"),
          p.percussion ? null : el("button", { type: "button", class: "ghost", onclick: () => this.nudge(0, 12) }, "1 オクターブ上"),
          p.percussion ? null : el("button", { type: "button", class: "ghost", onclick: () => this.nudge(0, -12) }, "1 オクターブ下"),
          el("button", { type: "button", class: "ghost danger", onclick: () => this.deleteSelected() }, "削除"));
        return;
      }
      const n = sel[0];
      const base = this.noteRef(n);
      const kids = [el("strong", {}, p.percussion ? DRUM_LABELS[n.drum] || n.drum : noteName(n.pitch, m.flats)),
        el("span", { class: "muted" }, where(m, n.tick))];
      if (!p.percussion) {
        kids.push(el("span", { class: "ed-pitch" },
          el("button", { type: "button", class: "ghost icon", "aria-label": "半音下げる", onclick: () => this.nudge(0, -1) }, "♭"),
          el("button", { type: "button", class: "ghost icon", "aria-label": "半音上げる", onclick: () => this.nudge(0, 1) }, "♯"),
          el("button", { type: "button", class: "ghost", onclick: () => this.nudge(0, -12) }, "8va↓"),
          el("button", { type: "button", class: "ghost", onclick: () => this.nudge(0, 12) }, "8va↑")));
      }
      const lens = lengthOptions(m);
      if (!lens.some((o) => o.value === n.dur)) lens.unshift({ value: n.dur, label: lengthLabel(m, n.dur) });
      kids.push(el("label", {}, "長さ ", select(lens, n.dur, (v) => {
        this.commit([{ op: "update_note", ...base, dur: Number(v) }], [n.key]);
      })));
      if (n.chord > 1) kids.push(el("span", { class: "muted small" }, "（和音の音はそろって長さが変わります）"));
      const vel = el("input", { type: "range", min: "1", max: "127", value: String(n.vel), class: "ed-vel" });
      vel.addEventListener("change", () => this.commit([{ op: "update_note", ...base, velocity: Number(vel.value) }], [n.key]));
      kids.push(el("label", {}, "強さ ", vel));
      if (p.fretted && n.fret) {
        const opts = [];
        p.strings.forEach((open, i) => {
          const f = n.pitch - open;
          if (f >= 0 && f <= p.max_fret) opts.push({ value: i + 1, label: `${i + 1} 弦 ${f} フレット` });
        });
        kids.push(el("label", {}, "TAB ", select(opts, n.fret[0], (v) => {
          this.commit([{ op: "set_fret", part: p.id, voice: n.voice, tick: n.tick, pitch: n.pitch, string: Number(v) }], [n.key]);
        })));
      }
      if (p.voices.length > 1 && !p.percussion) {
        const others = p.voices.filter((v) => v.number !== n.voice);
        kids.push(el("label", {}, "声部 ", select([{ value: "", label: this.voice().label }].concat(
          others.map((v) => ({ value: v.number, label: `→ ${v.label}` }))), "", (v) => {
          if (!v) return;
          this.commit([{ op: "update_note", ...base, to_voice: Number(v) }]);
        })));
      }
      kids.push(el("button", { type: "button", class: "ghost danger", onclick: () => this.deleteSelected() }, "削除"));
      this.inspector.replaceChildren(...kids);
    }

    renderStatus() {
      const n = this.ops.length;
      this.status.classList.toggle("error", !!this.error);
      this.status.textContent = this.error || this.message || (n ? `手動の編集 ${n} 件` : "まだ編集していません");
    }

    setZoom(d) {
      const i = Math.max(0, Math.min(ZOOMS.length - 1, ZOOMS.indexOf(this.zoom) + d));
      const center = (this.scroller.scrollLeft + this.scroller.clientWidth / 2 - GUTTER) / this.zoom;
      this.zoom = ZOOMS[i];
      this.layout();
      this.scroller.scrollLeft = Math.max(0, center * this.zoom + GUTTER - this.scroller.clientWidth / 2);
      this.draw();
    }

    // -- geometry --------------------------------------------------------------
    layout() {
      const p = this.part();
      const m = this.model;
      this.total = m.measure_count * m.ticks_per_bar;
      if (p && p.percussion) {
        this.rows = DRUM_ROWS.slice();
        this.rowH = 20;
      } else if (p) {
        let [lo, hi] = p.range;
        for (const v of p.voices) for (const e of v.events) for (const q of e[2]) { lo = Math.min(lo, q); hi = Math.max(hi, q); }
        lo = Math.max(0, lo - 2);
        hi = Math.min(127, hi + 2);
        this.rows = [];
        for (let q = hi; q >= lo; q--) this.rows.push(q);
        this.rowH = 12;
      } else {
        this.rows = [];
        this.rowH = 12;
      }
      this.spacer.style.width = `${GUTTER + this.total * this.zoom + 40}px`;
      this.spacer.style.height = `${HEAD + this.rows.length * this.rowH + 4}px`;
    }

    center() {
      const notes = this.notes();
      if (!notes.length || !this.rows.length) { this.scroller.scrollTop = 0; return; }
      const p = this.part();
      let row;
      if (p.percussion) row = DRUM_ROWS.indexOf("snare");
      else {
        const ps = notes.map((n) => n.pitch).sort((a, b) => a - b);
        row = this.rows.indexOf(ps[Math.floor(ps.length / 2)]);
      }
      this.scroller.scrollTop = Math.max(0, HEAD + row * this.rowH - this.scroller.clientHeight / 2);
    }

    rowOf(n) { return this.rows.indexOf(n.drum != null ? n.drum : n.pitch); }
    xOf(tick) { return GUTTER + tick * this.zoom - this.scroller.scrollLeft; }
    yOf(row) { return HEAD + row * this.rowH - this.scroller.scrollTop; }
    tickAt(x) { return (x - GUTTER + this.scroller.scrollLeft) / this.zoom; }
    rowAt(y) { return Math.floor((y - HEAD + this.scroller.scrollTop) / this.rowH); }

    snap(t) { return Math.round(t / this.grid) * this.grid; }
    floorSnap(t) { return Math.floor(t / this.grid) * this.grid; }

    point(e) {
      const r = this.canvas.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    }

    hit(x, y) {
      if (x < GUTTER || y < HEAD) return null;
      const row = this.rowAt(y);
      const t = this.tickAt(x);
      let best = null;
      for (const n of this.notes()) {
        if (this.rowOf(n) !== row || t < n.tick || t > n.tick + this.span(n)) continue;
        const right = this.xOf(n.tick + n.dur);
        best = { note: n, edge: n.drum == null && right - x <= EDGE && n.dur * this.zoom > EDGE * 2 };
      }
      return best;
    }

    selectedNotes() { return this.notes().filter((n) => this.selected.has(n.key)); }

    noteRef(n) {
      const p = this.part();
      return p.percussion ? { part: p.id, voice: n.voice, tick: n.tick, drum: n.drum }
        : { part: p.id, voice: n.voice, tick: n.tick, pitch: n.pitch };
    }

    // -- drawing ---------------------------------------------------------------
    colors() {
      const cs = getComputedStyle(this.root);
      const v = (name, dflt) => (cs.getPropertyValue(name) || "").trim() || dflt;
      return {
        card: v("--card", "#fff"), line: v("--line", "#e3e6ee"), text: v("--text", "#1d2130"),
        muted: v("--muted", "#667085"), primary: v("--primary", "#4b4fd8"), soft: v("--primary-soft", "#ecedfd"),
        bg: v("--bg", "#f4f5f8"), danger: v("--danger", "#c4314b"),
      };
    }

    draw() {
      const W = this.scroller.clientWidth;
      const H = this.scroller.clientHeight;
      if (!W || !H) return;
      const dpr = global.devicePixelRatio || 1;
      const c = this.canvas;
      c.style.width = `${W}px`;
      c.style.height = `${H}px`;
      c.style.transform = `translate(${this.scroller.scrollLeft}px, ${this.scroller.scrollTop}px)`;
      if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) {
        c.width = Math.round(W * dpr);
        c.height = Math.round(H * dpr);
      }
      const g = c.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      const col = this.colors();
      const m = this.model;
      const p = this.part();
      g.fillStyle = col.card;
      g.fillRect(0, 0, W, H);
      g.font = "11px system-ui, sans-serif";
      g.textBaseline = "middle";

      // rows
      const r0 = Math.max(0, this.rowAt(HEAD));
      const r1 = Math.min(this.rows.length - 1, this.rowAt(H));
      for (let r = r0; r <= r1; r++) {
        const y = this.yOf(r);
        const q = this.rows[r];
        if (p && !p.percussion && BLACK.has(((q % 12) + 12) % 12)) {
          g.fillStyle = col.bg;
          g.fillRect(GUTTER, y, W - GUTTER, this.rowH);
        }
        g.fillStyle = col.line;
        g.fillRect(GUTTER, y + this.rowH - (p && !p.percussion && q % 12 === 0 ? 1.5 : 0.5), W - GUTTER, p && !p.percussion && q % 12 === 0 ? 1.5 : 0.5);
      }
      if (p && !p.percussion && p.range) {  // shade what the instrument cannot play
        g.fillStyle = "rgba(128,128,128,0.12)";
        for (let r = r0; r <= r1; r++) {
          const q = this.rows[r];
          if (q < p.range[0] || q > p.range[1]) g.fillRect(GUTTER, this.yOf(r), W - GUTTER, this.rowH);
        }
      }

      // vertical grid
      const t0 = Math.max(0, Math.floor(this.tickAt(GUTTER) / this.grid) * this.grid);
      const t1 = Math.min(this.total, this.tickAt(W));
      for (let t = t0; t <= t1; t += this.grid) {
        const x = Math.round(this.xOf(t)) + 0.5;
        const bar = t % m.ticks_per_bar === 0;
        const beat = t % m.ticks_per_beat === 0;
        if (!bar && !beat && this.grid * this.zoom < 5) continue;
        g.strokeStyle = bar ? col.muted : beat ? col.line : col.line;
        g.globalAlpha = bar ? 0.8 : beat ? 1 : 0.45;
        g.beginPath();
        g.moveTo(x, HEAD);
        g.lineTo(x, H);
        g.stroke();
      }
      g.globalAlpha = 1;
      const endX = this.xOf(this.total);
      if (endX < W) {
        g.fillStyle = col.bg;
        g.fillRect(endX, HEAD, W - endX, H - HEAD);
      }

      // notes: the part's other voices faintly, then the edited voice
      if (p) {
        const cur = this.voice();
        if (!p.percussion) {
          for (const v of p.voices) {
            if (v === cur) continue;
            for (const n of notesOf(p, v)) this.drawNote(g, n, col, "other");
          }
        }
        const dragging = this.drag && this.drag.moved;
        for (const n of this.notes()) {
          const sel = this.selected.has(n.key);
          this.drawNote(g, n, col, sel ? (dragging ? "ghost" : "selected") : "note");
        }
        if (dragging) {
          for (const n of this.selectedNotes()) this.drawNote(g, this.dragged(n), col, "selected");
        }
      }

      // header: ruler + chord lane
      g.fillStyle = col.card;
      g.fillRect(0, 0, W, HEAD);
      g.fillStyle = col.bg;
      g.fillRect(GUTTER, RULER, W - GUTTER, CHORD_LANE);
      g.fillStyle = col.line;
      g.fillRect(0, HEAD - 1, W, 1);
      g.fillRect(0, RULER, W, 1);
      for (let bar = Math.floor(this.tickAt(GUTTER) / m.ticks_per_bar); bar < m.measure_count; bar++) {
        const x = this.xOf(bar * m.ticks_per_bar);
        if (x > W) break;
        g.fillStyle = col.muted;
        g.fillRect(Math.round(x), 0, 1, HEAD);
        g.fillStyle = col.text;
        g.fillText(String(bar + 1), x + 3, RULER / 2 + 1);
      }
      g.save();
      g.beginPath();
      g.rect(GUTTER, RULER, W - GUTTER, CHORD_LANE);
      g.clip();
      g.font = "bold 12px system-ui, sans-serif";
      for (const [tick, dur, label] of m.chords) {
        const x = this.xOf(tick);
        if (x + dur * this.zoom < GUTTER || x > W) continue;
        const hover = this.chordHover === tick;
        g.fillStyle = hover ? col.soft : "transparent";
        if (hover) g.fillRect(x, RULER + 1, dur * this.zoom, CHORD_LANE - 2);
        g.fillStyle = label === "N.C." ? col.muted : col.primary;
        g.fillRect(Math.round(x), RULER + 3, 2, CHORD_LANE - 6);
        g.fillText(label, x + 5, RULER + CHORD_LANE / 2);
      }
      g.restore();

      // gutter: row labels
      g.fillStyle = col.card;
      g.fillRect(0, HEAD, GUTTER, H - HEAD);
      g.fillStyle = col.line;
      g.fillRect(GUTTER - 1, 0, 1, H);
      g.font = "11px system-ui, sans-serif";
      for (let r = r0; r <= r1; r++) {
        const q = this.rows[r];
        const y = this.yOf(r) + this.rowH / 2;
        if (p && p.percussion) {
          g.fillStyle = col.text;
          g.fillText(DRUM_LABELS[q] || q, 4, y);
        } else if (p) {
          const black = BLACK.has(((q % 12) + 12) % 12);
          g.fillStyle = black ? col.muted : col.text;
          if (!black || this.rowH >= 12) {
            if (q % 12 === 0 || !black) g.fillText(noteName(q, m.flats), q % 12 === 0 ? 4 : 18, y);
          }
        }
      }
      g.fillStyle = col.card;
      g.fillRect(0, 0, GUTTER - 1, HEAD - 1);
      g.fillStyle = col.muted;
      g.fillText("小節", 4, RULER / 2 + 1);
      g.fillText("コード", 4, RULER + CHORD_LANE / 2);
    }

    dragged(n, d = this.drag) {
      const out = { ...n };
      if (d.mode === "resize") out.dur = Math.max(this.grid, n.dur + d.dt);
      else {
        out.tick = n.tick + d.dt;
        const row = this.rowOf(n) + d.drow;
        const it = this.rows[Math.max(0, Math.min(this.rows.length - 1, row))];
        if (n.drum != null) out.drum = it; else out.pitch = it;
      }
      return out;
    }

    drawNote(g, n, col, style) {
      const row = this.rowOf(n);
      if (row < 0) return;
      const x = this.xOf(n.tick);
      const y = this.yOf(row);
      const w = Math.max(3, this.span(n) * this.zoom - 1);
      if (x + w < GUTTER || x > this.scroller.clientWidth || y + this.rowH < HEAD || y > this.scroller.clientHeight) return;
      const h = this.rowH - 2;
      g.globalAlpha = style === "other" ? 0.28 : style === "ghost" ? 0.35 : 1;
      g.fillStyle = style === "other" ? col.muted : col.primary;
      if (style === "note") g.globalAlpha = 0.45 + 0.55 * (n.vel / 127);
      g.fillRect(x, y + 1, w, h);
      if (style === "selected") {
        g.strokeStyle = col.text;
        g.lineWidth = 2;
        g.strokeRect(x + 1, y + 2, w - 2, h - 2);
        g.lineWidth = 1;
      }
      g.globalAlpha = 1;
      if (style !== "other" && w > 26 && this.rowH >= 12) {
        const p = this.part();
        let label = n.drum != null ? "" : noteName(n.pitch, this.model.flats);
        if (p && p.fretted && n.fret && w > 58) label += ` ${n.fret[0]}弦${n.fret[1]}`;
        if (label) {
          g.fillStyle = "#fff";
          g.font = "10px system-ui, sans-serif";
          g.fillText(label, x + 3, y + this.rowH / 2);
        }
      }
    }

    // -- pointer ---------------------------------------------------------------
    onDown(e) {
      this.scroller.focus({ preventScroll: true });
      const { x, y } = this.point(e);
      if (y >= RULER && y < HEAD && x >= GUTTER) {  // chord changes snap to beats
        const tpb = this.model.ticks_per_beat;
        const t = Math.floor(this.tickAt(x) / tpb) * tpb;
        if (t >= 0 && t < this.total) this.editChord(t);
        return;
      }
      if (y < HEAD || x < GUTTER) {
        const r = this.rowAt(y);
        if (x < GUTTER && y >= HEAD && this.rows[r] != null && this.sound) {
          const it = this.rows[r];
          blip(typeof it === "number" ? it : null, typeof it === "string" ? it : null);
        }
        return;
      }
      const hit = this.hit(x, y);
      if (!hit) {
        if (!e.shiftKey && this.selected.size) { this.selected.clear(); this.renderInspector(); this.draw(); }
        return;
      }
      const n = hit.note;
      if (e.shiftKey) {
        if (this.selected.has(n.key)) this.selected.delete(n.key); else this.selected.add(n.key);
      } else if (!this.selected.has(n.key)) {
        this.selected = new Set([n.key]);
      }
      if (this.sound && this.selected.has(n.key)) blip(n.pitch, n.drum);
      this.canvas.setPointerCapture(e.pointerId);
      this.drag = { mode: hit.edge ? "resize" : "move", x0: x, y0: y, t0: this.tickAt(x), dt: 0, drow: 0, moved: false };
      this.renderInspector();
      this.draw();
    }

    onMove(e) {
      const { x, y } = this.point(e);
      if (!this.drag) {
        const hit = this.hit(x, y);
        this.canvas.style.cursor = y >= RULER && y < HEAD && x >= GUTTER ? "pointer"
          : hit ? (hit.edge ? "ew-resize" : "grab") : "default";
        return;
      }
      const d = this.drag;
      if (!d.moved && Math.abs(x - d.x0) < 3 && Math.abs(y - d.y0) < 3) return;
      d.moved = true;
      const sel = this.selectedNotes();
      let dt = this.snap(this.tickAt(x) - d.t0);
      if (d.mode === "move") {
        const minTick = Math.min(...sel.map((n) => n.tick));
        const maxEnd = Math.max(...sel.map((n) => n.tick));
        dt = Math.max(-minTick, Math.min(this.total - 1 - maxEnd, dt));
        let drow = Math.round((y - d.y0) / this.rowH);
        const rows = sel.map((n) => this.rowOf(n));
        drow = Math.max(-Math.min(...rows), Math.min(this.rows.length - 1 - Math.max(...rows), drow));
        if (drow !== d.drow && this.sound && sel.length === 1) {
          const it = this.rows[rows[0] + drow];
          blip(typeof it === "number" ? it : null, typeof it === "string" ? it : null);
        }
        d.drow = drow;
      }
      d.dt = dt;
      this.canvas.style.cursor = d.mode === "resize" ? "ew-resize" : "grabbing";
      this.draw();
    }

    onUp(e) {
      const d = this.drag;
      this.drag = null;
      if (!d || !d.moved || (d.dt === 0 && d.drow === 0)) { this.draw(); return; }
      const sel = this.selectedNotes();
      const p = this.part();
      const ops = [];
      const keys = [];
      if (d.mode === "resize") {
        for (const n of sel) {
          const dur = Math.max(this.grid, Math.min(this.total - n.tick, n.dur + d.dt));
          if (dur !== n.dur) ops.push({ op: "update_note", ...this.noteRef(n), dur });
          keys.push(n.key);
        }
      } else {
        // move the notes in the order that keeps them from landing on each other
        const order = sel.slice().sort((a, b) => (d.dt > 0 ? b.tick - a.tick : a.tick - b.tick)
          || (d.drow > 0 ? this.rowOf(b) - this.rowOf(a) : this.rowOf(a) - this.rowOf(b)));
        for (const n of order) {
          const to = this.dragged(n, d);
          const op = { op: "update_note", ...this.noteRef(n) };
          if (to.tick !== n.tick) op.to_tick = to.tick;
          if (p.percussion && to.drum !== n.drum) {
            op.to_drum = to.drum;
            if (this.drumVoice(to.drum) !== n.voice) op.to_voice = this.drumVoice(to.drum);
          }
          if (!p.percussion && to.pitch !== n.pitch) op.to_pitch = to.pitch;
          ops.push(op);
          keys.push(`${p.percussion ? this.drumVoice(to.drum) : n.voice}:${to.tick}:${p.percussion ? to.drum : to.pitch}`);
        }
      }
      if (ops.length) this.commit(ops, keys); else this.draw();
    }

    onDouble(e) {
      const { x, y } = this.point(e);
      if (x < GUTTER || y < HEAD || this.hit(x, y)) return;
      const p = this.part();
      const v = this.voice();
      const row = this.rowAt(y);
      if (!p || !v || this.rows[row] == null) return;
      const tick = Math.max(0, Math.min(this.total - 1, this.floorSnap(this.tickAt(x))));
      const it = this.rows[row];
      const voice = p.percussion ? this.drumVoice(it) : v.number;
      const op = { op: "add_note", part: p.id, voice, tick, dur: Math.min(this.length, this.total - tick) };
      if (p.percussion) op.drum = it; else op.pitch = it;
      if (this.sound) blip(p.percussion ? null : it, p.percussion ? it : null);
      this.commit([op], [`${voice}:${tick}:${it}`]);
    }

    onKey(e) {
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key;
      if (mod && (k === "z" || k === "Z")) { e.preventDefault(); if (e.shiftKey) this.redo(); else this.undo(); return; }
      if (mod && (k === "y" || k === "Y")) { e.preventDefault(); this.redo(); return; }
      if (k === "Escape") { this.selected.clear(); this.renderInspector(); this.draw(); return; }
      if (!this.selected.size) return;
      if (k === "Delete" || k === "Backspace") { e.preventDefault(); this.deleteSelected(); return; }
      if (k === "ArrowUp" || k === "ArrowDown") {
        e.preventDefault();
        const p = this.part();
        const step = p && p.percussion ? 1 : (e.shiftKey ? 12 : 1);
        this.nudge(0, k === "ArrowUp" ? step : -step);
        return;
      }
      if (k === "ArrowLeft" || k === "ArrowRight") {
        e.preventDefault();
        this.nudge(k === "ArrowRight" ? this.grid : -this.grid, 0);
      }
    }

    // -- operations ------------------------------------------------------------
    nudge(dt, dp) {
      const sel = this.selectedNotes();
      const p = this.part();
      if (!sel.length || !p) return;
      const ops = [];
      const keys = [];
      const order = sel.slice().sort((a, b) => (dt > 0 ? b.tick - a.tick : a.tick - b.tick)
        || (dp > 0 ? (b.pitch || 0) - (a.pitch || 0) : (a.pitch || 0) - (b.pitch || 0)));
      for (const n of order) {
        const op = { op: "update_note", ...this.noteRef(n) };
        const tick = Math.max(0, Math.min(this.total - 1, n.tick + dt));
        if (tick !== n.tick) op.to_tick = tick;
        let it = p.percussion ? n.drum : n.pitch;
        if (p.percussion) {
          const r = Math.max(0, Math.min(DRUM_ROWS.length - 1, DRUM_ROWS.indexOf(n.drum) - dp));
          if (DRUM_ROWS[r] !== n.drum) {
            op.to_drum = it = DRUM_ROWS[r];
            if (this.drumVoice(it) !== n.voice) op.to_voice = this.drumVoice(it);
          }
        } else {
          const q = Math.max(0, Math.min(127, n.pitch + dp));
          if (q !== n.pitch) op.to_pitch = it = q;
        }
        if (op.to_tick == null && op.to_pitch == null && op.to_drum == null) continue;
        ops.push(op);
        keys.push(`${p.percussion ? this.drumVoice(it) : n.voice}:${tick}:${it}`);
      }
      if (!ops.length) return;
      if (this.sound && sel.length === 1) blip(p.percussion ? null : keys[0].split(":")[2] * 1, p.percussion ? keys[0].split(":")[2] : null);
      this.commit(ops, keys);
    }

    deleteSelected() {
      const sel = this.selectedNotes();
      if (!sel.length) return;
      this.commit(sel.map((n) => ({ op: "delete_note", ...this.noteRef(n) })), []);
    }

    editChord(tick) {
      const m = this.model;
      const at = m.chords.find(([t]) => t === tick);
      const cover = m.chords.find(([t, d]) => t <= tick && tick < t + d);
      const input = el("input", { value: at ? at[2] : "", maxlength: "20", placeholder: "例: Am7, F#m7-5, G/B", class: "ed-chord-input" });
      const box = el("div", { class: "ed-chord-popup", role: "dialog", "aria-label": "コードの変更" });
      const close = () => { box.remove(); this.chordHover = null; this.draw(); this.scroller.focus({ preventScroll: true }); };
      const submit = (symbol) => {
        close();
        if (symbol === (at ? at[2] : null)) return;
        this.commit([{ op: "set_chord", tick, symbol }]);
      };
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); const v = input.value.trim(); if (v) submit(v); }
        if (e.key === "Escape") { e.preventDefault(); close(); }
      });
      box.append(
        el("div", { class: "ed-chord-title" }, `${where(m, tick)}のコード`, cover && !at ? el("span", { class: "muted" }, `（いまは ${cover[2]}）`) : null),
        input,
        el("div", { class: "ed-chord-actions" },
          el("button", { type: "button", class: "primary", onclick: () => { const v = input.value.trim(); if (v) submit(v); } }, "決定"),
          el("button", { type: "button", class: "ghost", onclick: () => submit("N.C.") }, "N.C.（コードなし）"),
          at ? el("button", { type: "button", class: "ghost danger", onclick: () => submit("") }, "この変わり目を削除") : null,
          el("button", { type: "button", class: "ghost", onclick: close }, "キャンセル")));
      const x = Math.max(GUTTER, Math.min(this.scroller.clientWidth - 260, this.xOf(tick)));
      box.style.left = `${x + this.scroller.offsetLeft}px`;
      box.style.top = `${this.scroller.offsetTop + HEAD + 2}px`;
      this.root.querySelectorAll(".ed-chord-popup").forEach((b) => b.remove());
      this.root.append(box);
      this.chordHover = tick;
      this.draw();
      input.focus();
      input.select();
    }

    /** One gesture: preview it at once, then let the server apply the whole edit list. */
    commit(ops, selectKeys) {
      this.error = "";
      this.message = "保存中…";
      this.ops.push(...ops);
      this.groups.push(ops.length);
      this.redoStack = [];
      const preview = JSON.parse(JSON.stringify(this.model));
      for (const op of ops) localApply(preview, op);
      this.model = preview;
      if (selectKeys) this.selected = new Set(selectKeys);
      this.refreshSoft();
      this.sync();
    }

    undo() {
      if (!this.groups.length) return;
      const n = this.groups.pop();
      this.redoStack.push(this.ops.splice(this.ops.length - n, n));
      this.selected.clear();
      this.message = "元に戻しています…";
      this.error = "";
      this.refreshSoft();
      this.sync();
    }

    redo() {
      if (!this.redoStack.length) return;
      const ops = this.redoStack.pop();
      this.ops.push(...ops);
      this.groups.push(ops.length);
      this.message = "やり直しています…";
      this.error = "";
      this.refreshSoft();
      this.sync();
    }

    reset() {
      if (!this.ops.length) return;
      if (!global.confirm(`手動の編集 ${this.ops.length} 件をすべて取り消して、作成したときの楽譜に戻しますか？`)) return;
      this.redoStack = [];
      this.ops = [];
      this.groups = [];
      this.selected.clear();
      this.message = "元の楽譜に戻しています…";
      this.refreshSoft();
      this.sync();
    }

    refreshSoft() {
      this.renderToolbar();
      this.layout();
      this.renderInspector();
      this.renderStatus();
      this.draw();
    }

    sync() {
      if (this.inflight) { this.dirty = true; return; }
      this.inflight = true;
      this.dirty = false;
      const ops = this.ops.slice();
      Promise.resolve(this.opts.apply(ops)).then((view) => {
        this.confirmed = { ops, model: view.editor };
        if (this.dirty) return;  // newer edits are queued: their answer will be drawn
        this.setModel(view.editor);
        this.message = "";
        if (this.opts.onChange) this.opts.onChange(view);
      }).catch((err) => {
        const msg = String((err && err.message) || err);
        const m = /^(\d+) 番目の編集: /.exec(msg);
        const bad = m ? Number(m[1]) - 1 : null;
        // drop the failing operation and everything after it (it was built on the failed state)
        const keep = bad != null && bad >= this.confirmed.ops.length && bad <= this.ops.length ? bad : this.confirmed.ops.length;
        this.ops = this.ops.slice(0, keep);
        let sum = 0;
        const groups = [];
        for (const g of this.groups) { if (sum + g > keep) break; groups.push(g); sum += g; }
        if (sum < keep) groups.push(keep - sum);
        this.groups = groups;
        this.redoStack = [];
        this.error = `この編集はできません: ${m ? msg.slice(m[0].length) : msg}`;
        this.message = "";
        this.setModel(this.confirmed.model);
        if (keep !== this.confirmed.ops.length) this.dirty = true;
      }).finally(() => {
        this.inflight = false;
        if (this.dirty) this.sync();
        else this.renderStatus();
      });
    }

    setModel(model) {
      const keepPart = this.partId;
      const keepVoice = this.voiceNumber;
      this.model = model;
      const parts = this.editableParts();
      if (!parts.some((p) => p.id === keepPart)) this.partId = parts.length ? parts[0].id : null;
      const p = this.part();
      this.voiceNumber = p && p.voices.some((v) => v.number === keepVoice) ? keepVoice : p ? p.voices[0].number : null;
      const keys = new Set(this.notes().map((n) => n.key));
      this.selected = new Set([...this.selected].filter((k) => keys.has(k)));
      this.renderSong();
      this.refreshSoft();
    }

    /** Select the note nearest to a score position (clicks on the rendered score). */
    focusNote(partIndex, tick, pitch) {
      const parts = this.model.parts;
      const p = parts[partIndex];
      if (!p || p.chart || !p.voices.length) return false;
      let best = null;
      for (const v of p.voices) {
        for (const n of notesOf(p, v)) {
          const d = Math.abs(n.tick - tick) * 4 + (pitch == null || n.pitch == null ? 0 : Math.abs(n.pitch - pitch));
          if (!best || d < best.d) best = { d, n };
        }
      }
      if (!best || best.d > 24) return false;
      this.partId = p.id;
      this.voiceNumber = best.n.voice;
      this.selected = new Set([best.n.key]);
      this.refresh(false);
      const x = GUTTER + best.n.tick * this.zoom;
      const row = this.rowOf(best.n);
      this.scroller.scrollLeft = Math.max(0, x - this.scroller.clientWidth / 3);
      this.scroller.scrollTop = Math.max(0, HEAD + row * this.rowH - this.scroller.clientHeight / 2);
      this.draw();
      return true;
    }

    // -- Claude に頼む -----------------------------------------------------------
    toggleAssist(on) {
      this.assistOpen = on == null ? !this.assistOpen : !!on;
      this.renderToolbar();
      this.renderAssist();
      if (this.assistOpen && this.assistText) this.assistText.focus();
    }

    /** The request form (built when the panel opens; typing does not re-render it) and its results. */
    renderAssist() {
      const asst = this.opts.assist;
      this.assistBox.hidden = !this.assistOpen || !asst;
      if (!this.assistOpen || !asst) return;
      const a = this.assistState;
      const m = this.model;
      const access = asst.access || { ok: true, text: "" };
      const ta = el("textarea", { rows: "3", maxlength: "1000", class: "ed-assist-text", placeholder: ASSIST_EXAMPLES,
        "aria-label": "Claude への指示", value: a.instruction });
      ta.addEventListener("input", () => { a.instruction = ta.value; this.renderAssistOut(); });
      ta.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); this.askClaude(); }
      });
      this.assistText = ta;
      const partSel = select([{ value: "", label: "すべてのパート" }].concat(m.parts.map((p) => ({ value: p.id, label: p.name }))),
        a.part, (v) => { a.part = v; });
      const bar = (key, placeholder) => {
        const input = el("input", { type: "number", min: "1", max: String(m.measure_count), step: "1", placeholder,
          value: a[key], class: "ed-bar", "aria-label": key === "from" ? "始めの小節" : "終わりの小節" });
        input.addEventListener("change", () => { a[key] = input.value; this.renderAssistOut(); });
        return input;
      };
      const from = bar("from", "1");
      const to = bar("to", String(m.measure_count));
      const fromSelection = el("button", { type: "button", class: "ghost", title: "ピアノロールで選んだ音符の小節とパートにする",
        onclick: () => {
          const bars = barsOf(m, this.selectedNotes());
          if (!bars) { a.error = "ピアノロールで音符を選んでから押してください"; this.renderAssistOut(); return; }
          [a.from, a.to] = bars.map(String);
          from.value = a.from;
          to.value = a.to;
          if (this.partId) { a.part = this.partId; partSel.value = this.partId; }
          a.error = "";
          this.renderAssistOut();
        } }, "選択中の音符から");
      this.assistAskBtn = el("button", { type: "button", class: "primary", onclick: () => this.askClaude() }, "Claude に頼む");
      this.assistOut = el("div", { class: "ed-assist-out", "aria-live": "polite" });
      this.assistBox.replaceChildren(
        el("div", { class: "ed-assist-head" }, el("strong", {}, "Claude に頼む"),
          el("span", { class: "muted small" }, "やりたいことを言葉で伝えると、Claude が楽譜の変更を提案します。内容を確かめてから適用できます。")),
        ta,
        el("div", { class: "ed-row" },
          el("label", {}, "変えるパート ", partSel),
          el("label", {}, "小節 ", from, "〜", to), fromSelection,
          el("label", {}, "考える深さ ", select(EFFORTS, a.effort, (v) => { a.effort = v; })),
          el("span", { class: "ed-spacer-flex" }), this.assistAskBtn),
        el("p", { class: access.ok ? "hint small ed-assist-note" : "error small ed-assist-note" }, access.ok
          ? `${asst.cost ? asst.cost + "。" : ""}送るのは楽譜の音符・コードと指示だけです（Ctrl+Enter でも頼めます）。`
          : access.text),
        this.assistOut);
      this.renderAssistOut();
    }

    assistRange() {
      const a = this.assistState;
      const n = this.model.measure_count;
      const from = a.from ? Number(a.from) : 1;
      const to = a.to ? Number(a.to) : n;
      return { from, to, given: !!(a.from || a.to) };
    }

    renderAssistOut() {
      if (!this.assistOut || this.assistBox.hidden) return;
      const a = this.assistState;
      const asst = this.opts.assist;
      const access = asst.access || { ok: true };
      const running = !!(a.task && a.task.state === "running");
      this.assistAskBtn.disabled = running || !access.ok || !a.instruction.trim();
      const out = [];
      const r = this.assistRange();
      const max = asst.maxBars || 64;
      if (r.from > r.to) out.push(el("p", { class: "error small" }, "小節の範囲が逆です（始め ≦ 終わり）"));
      else if (r.to - r.from + 1 > max) {
        out.push(el("p", { class: "hint small" }, `Claude が一度に見られるのは ${max} 小節までです。`
          + `${r.from}〜${r.from + max - 1} 小節を送ります（ほかの小節は小節の範囲を指定して頼んでください）。`));
      }
      this.assistWaitMsg = null;
      if (running) {
        this.assistWaitMsg = el("span", {}, a.task.message || "Claude が考えています…");
        out.push(el("div", { class: "ed-assist-wait" }, el("span", { class: "ed-spinner", "aria-hidden": "true" }),
          this.assistWaitMsg,
          a.task.id ? el("button", { type: "button", class: "ghost", onclick: () => this.cancelAssist() }, "中止") : null));
      }
      if (a.error) out.push(el("p", { class: "error" }, a.error));
      if (a.notice) out.push(el("p", { class: "ed-assist-notice" }, a.notice));
      const p = a.proposal;
      if (p) {
        out.push(el("p", { class: "ed-assist-summary" }, el("strong", {}, "Claude: "), p.summary || "（説明はありません）"));
        if (p.truncated) {
          out.push(el("p", { class: "hint small" }, `Claude が見たのは ${p.window[0]}〜${p.window[1]} 小節だけです。`));
        }
        if (!p.changes.length) {
          out.push(el("p", { class: "hint" }, "変更の提案はありませんでした。指示を変えてもう一度頼めます。"));
        } else {
          const list = el("ul", { class: "ed-assist-list" });
          p.changes.forEach((c, i) => {
            const box = el("input", { type: "checkbox", checked: c.applied && a.checked.has(i), disabled: !c.applied });
            box.addEventListener("change", () => {
              if (box.checked) a.checked.add(i); else a.checked.delete(i);
              this.renderAssistOut();
            });
            list.append(el("li", { class: c.applied ? "" : "skipped" }, el("label", {}, box,
              el("span", {}, el("strong", {}, c.label),
                c.reason ? el("span", { class: "muted" }, ` — ${c.reason}`) : null,
                c.note ? el("span", { class: "ed-assist-skip" }, c.applied ? ` （${c.note}）` : ` （適用できません: ${c.note}）`) : null))));
          });
          out.push(list);
          const ops = proposalOps(p.changes, a.checked);
          out.push(el("div", { class: "ed-assist-actions" },
            el("button", { type: "button", class: "primary", disabled: !ops.length, onclick: () => this.applyProposal() },
              "選んだ変更を適用"),
            el("button", { type: "button", class: "ghost", onclick: () => { a.proposal = null; a.notice = ""; this.renderAssistOut(); } },
              "破棄"),
            el("span", { class: "muted small" }, "適用した変更は「↶ 元に戻す」1 回でまとめて取り消せます。")));
        }
      }
      this.assistOut.replaceChildren(...out);
    }

    async askClaude() {
      const a = this.assistState;
      const asst = this.opts.assist;
      if (!asst || (a.task && a.task.state === "running")) return;
      const instruction = a.instruction.trim();
      if (!instruction) return;
      const r = this.assistRange();
      const ops = this.ops.slice();
      const body = { instruction, ops, parts: a.part ? [a.part] : [], from_bar: a.from ? r.from : null,
        to_bar: a.to ? r.to : null, effort: a.effort };
      Object.assign(a, { error: "", notice: "", proposal: null, sentOps: JSON.stringify(ops),
        task: { state: "running", message: "Claude に依頼しています…" } });
      this.renderAssistOut();
      try {
        let t = await asst.start(body);
        let shown = null;  // the task id whose waiting line is on screen
        while (!this.destroyed) {
          a.task = t;
          if (t.state === "running" && shown === t.id && this.assistWaitMsg && this.assistWaitMsg.isConnected) {
            this.assistWaitMsg.textContent = t.message || "Claude が考えています…";  // keep the 中止 button in place
          } else {
            this.renderAssistOut();
            shown = t.id;
          }
          if (t.state !== "running") break;
          await new Promise((res) => setTimeout(res, asst.interval || 1000));
          if (this.destroyed) return;
          t = await asst.poll(t.id);
        }
        if (t.state === "done" && t.proposal) {
          a.proposal = t.proposal;
          a.checked = new Set(t.proposal.changes.map((c, i) => (c.applied ? i : -1)).filter((i) => i >= 0));
        } else if (t.state === "failed") {
          a.error = `Claude に頼めませんでした: ${t.error || "原因不明のエラー"}`;
        } else if (t.state === "cancelled") {
          a.notice = "中止しました。";
        }
      } catch (err) {
        a.error = String((err && err.message) || err);
      } finally {
        if (a.task && a.task.state === "running") a.task = null;
        if (!this.destroyed) this.renderAssistOut();
      }
    }

    async cancelAssist() {
      const a = this.assistState;
      const t = a.task;
      if (!t || !t.id || t.state !== "running") return;
      try { a.task = await this.opts.assist.cancel(t.id); } catch (err) { /* the poll reports the state */ }
      if (this.assistWaitMsg && this.assistWaitMsg.isConnected && a.task.state === "running") {
        this.assistWaitMsg.textContent = a.task.message || "中止しています…";
      } else {
        this.renderAssistOut();
      }
    }

    applyProposal() {
      const a = this.assistState;
      const p = a.proposal;
      if (!p) return;
      const ops = proposalOps(p.changes, a.checked);
      if (!ops.length) return;
      const n = p.changes.filter((c, i) => c.applied && a.checked.has(i)).length;
      const stale = JSON.stringify(this.ops) !== a.sentOps;
      this.commit(ops);
      a.proposal = null;
      a.notice = `Claude の変更 ${n} 件を適用しました。「↶ 元に戻す」でまとめて取り消せます。`
        + (stale ? "（頼んだあとに楽譜を編集したため、当てはまらない変更があるかもしれません）" : "");
      this.renderAssistOut();
    }

    destroy() {
      this.destroyed = true;
      const t = this.assistState.task;
      if (t && t.id && t.state === "running" && this.opts.assist) {
        Promise.resolve(this.opts.assist.cancel(t.id)).catch(() => {});
      }
      this.resizeObserver.disconnect();
      this.root.replaceChildren();
      this.root.classList.remove("score-editor");
    }
  }

  function mount(root, options) { return new Editor(root, options); }

  global.MsmEditor = { mount, Editor, _internal: { noteName, gridOptions, lengthOptions, localApply, notesOf, where,
    proposalOps, barsOf } };
})(typeof window !== "undefined" ? window : globalThis);
