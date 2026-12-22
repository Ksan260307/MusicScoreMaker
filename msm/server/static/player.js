/* Music Score Maker — MIDI player (shared by the Web UI and the project page).
 *
 *   MsmMidi.parse(arrayBuffer)    Standard MIDI File (format 0/1) -> song: parts, notes in seconds, tempo map
 *   new MsmMidi.Player()          Web Audio playback of a song: play / pause / seek / speed / volume / mute
 *   MsmMidi.mount(el, options)    player controls, optionally moving an OpenSheetMusicDisplay cursor
 *
 * Everything is synthesized in the browser (nothing is downloaded): plucked strings (guitar, bass,
 * ukulele) with Karplus-Strong, piano and mallets with decaying partials, voice / strings / winds /
 * organ with filtered oscillators, and drums with noise bursts and pitch sweeps.
 */
(function (global) {
  "use strict";

  const MAX_BYTES = 16 * 1024 * 1024;
  const MAX_NOTES = 200000;
  const LOOKAHEAD = 0.25; // seconds of audio scheduled ahead of the playhead
  const HIDDEN_LOOKAHEAD = 1.5;
  const TICK_MS = 30;
  const START_DELAY = 0.06;

  class MidiError extends Error {}

  // ------------------------------------------------------------------------------------------ parsing
  const utf8 = typeof TextDecoder !== "undefined" ? new TextDecoder("utf-8") : null;

  function decodeText(bytes) {
    if (utf8) {
      try { return utf8.decode(bytes).replace(/\0+$/, ""); } catch (e) { /* fall through */ }
    }
    return String.fromCharCode.apply(null, Array.from(bytes)).replace(/\0+$/, "");
  }

  function parse(buffer) {
    const data = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (data.length > MAX_BYTES) throw new MidiError("MIDI ファイルが大きすぎます");
    let pos = 0;
    const need = (n) => { if (pos + n > data.length) throw new MidiError("MIDI ファイルが途中で切れています"); };
    const u8 = () => { need(1); return data[pos++]; };
    const u16 = () => { need(2); const v = (data[pos] << 8) | data[pos + 1]; pos += 2; return v; };
    const u32 = () => {
      need(4);
      const v = data[pos] * 0x1000000 + ((data[pos + 1] << 16) | (data[pos + 2] << 8) | data[pos + 3]);
      pos += 4;
      return v;
    };
    const id4 = () => { need(4); const s = String.fromCharCode(data[pos], data[pos + 1], data[pos + 2], data[pos + 3]); pos += 4; return s; };
    const vlq = () => {
      let v = 0;
      for (let i = 0; i < 4; i++) {
        const b = u8();
        v = (v << 7) | (b & 0x7f);
        if (!(b & 0x80)) return v;
      }
      throw new MidiError("MIDI の可変長データが不正です");
    };

    if (data.length < 14 || id4() !== "MThd") throw new MidiError("MIDI ファイル（.mid）ではありません");
    const hlen = u32();
    if (hlen < 6) throw new MidiError("MIDI のヘッダーが不正です");
    const format = u16();
    const ntrks = u16();
    const division = u16();
    pos += hlen - 6;
    if (division & 0x8000) throw new MidiError("SMPTE 形式の時間単位の MIDI には対応していません");
    const ppq = division;
    if (!ppq) throw new MidiError("MIDI の時間単位が不正です");
    if (format > 2) throw new MidiError(`未対応の MIDI 形式です（format ${format}）`);

    const tempos = [];
    const timeSigs = [];
    const raw = []; // notes: {track, ch, program, pitch, vel, a, b} in ticks
    const names = [];
    let endTick = 0;
    let trackIndex = 0;
    while (trackIndex < ntrks && pos + 8 <= data.length) {
      const id = id4();
      const len = u32();
      const end = pos + len;
      if (end > data.length) throw new MidiError("MIDI のトラックが途中で切れています");
      if (id !== "MTrk") { pos = end; continue; } // unknown chunk
      const t = trackIndex++;
      let tick = 0;
      let status = 0;
      let name = "";
      const program = new Array(16).fill(0);
      const open = new Map(); // ch * 128 + pitch -> [{a, vel, program}]
      while (pos < end) {
        tick += vlq();
        const b = data[pos];
        if (b & 0x80) { status = b; pos++; } else if (!status || status >= 0xf0) {
          throw new MidiError("MIDI のイベントが不正です");
        }
        if (status === 0xff) {
          const type = u8();
          const l = vlq();
          need(l);
          if (type === 0x51 && l === 3) {
            tempos.push({ tick, uspq: (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2] });
          } else if (type === 0x58 && l >= 2) {
            timeSigs.push({ tick, numerator: data[pos], denominator: 1 << Math.min(6, data[pos + 1]) });
          } else if (type === 0x03 && !name) {
            name = decodeText(data.subarray(pos, pos + l)).trim();
          } else if (type === 0x2f) {
            pos += l;
            status = 0;
            break;
          }
          pos += l;
          status = 0; // meta events cancel running status
          continue;
        }
        if (status === 0xf0 || status === 0xf7) {
          const l = vlq();
          need(l);
          pos += l;
          status = 0;
          continue;
        }
        if (status > 0xf0) throw new MidiError("MIDI のイベントが不正です");
        const type = status & 0xf0;
        const ch = status & 0x0f;
        const d1 = u8() & 0x7f;
        const d2 = type === 0xc0 || type === 0xd0 ? 0 : u8() & 0x7f;
        if (type === 0x90 && d2 > 0) {
          const key = ch * 128 + d1;
          if (!open.has(key)) open.set(key, []);
          open.get(key).push({ a: tick, vel: d2, program: program[ch] });
        } else if (type === 0x80 || type === 0x90) {
          const list = open.get(ch * 128 + d1);
          if (list && list.length) {
            const n = list.shift();
            raw.push({ track: t, ch, program: n.program, pitch: d1, vel: n.vel, a: n.a, b: tick });
          }
        } else if (type === 0xc0) {
          program[ch] = d1;
        }
        if (raw.length > MAX_NOTES) throw new MidiError("音符が多すぎるため再生できません");
      }
      for (const [key, list] of open) { // notes never released end with the track
        for (const n of list) raw.push({ track: t, ch: key >> 7, program: n.program, pitch: key & 127, vel: n.vel, a: n.a, b: tick });
      }
      names[t] = name;
      endTick = Math.max(endTick, tick);
      pos = end;
    }
    if (!trackIndex) throw new MidiError("MIDI にトラックがありません");

    const map = tempoMap(tempos, ppq);
    const parts = []; // one per track and channel, in that order
    const partOf = new Map();
    for (const n of raw.slice().sort((x, y) => x.track - y.track || x.ch - y.ch || x.a - y.a)) {
      const key = `${n.track}:${n.ch}`;
      if (partOf.has(key)) continue;
      partOf.set(key, parts.length);
      parts.push({ index: parts.length, track: n.track, channel: n.ch, program: n.program, drums: n.ch === 9,
        name: "", notes: 0 });
    }
    const minLen = ppq / 16;
    const notes = [];
    for (const n of raw.sort((x, y) => x.a - y.a || x.track - y.track || x.pitch - y.pitch)) {
      const p = partOf.get(`${n.track}:${n.ch}`);
      const b = Math.max(n.b, n.a + minLen);
      notes.push({ part: p, pitch: n.pitch, vel: n.vel, start: map.toSec(n.a), end: map.toSec(b), tick: n.a });
      parts[p].notes++;
    }
    const perTrack = {};
    for (const p of parts) perTrack[p.track] = (perTrack[p.track] || 0) + 1;
    for (const p of parts) {
      const base = names[p.track] || (p.drums ? "ドラム" : gmLabel(p.program));
      p.name = perTrack[p.track] > 1 ? `${base}（ch ${p.channel + 1}）` : base;
      p.timbre = timbreOf(p.program, p.drums);
    }
    const lastNote = notes.reduce((m, n) => Math.max(m, n.end), 0);
    return {
      format, ppq, parts, notes,
      duration: Math.max(lastNote, map.toSec(endTick) || 0),
      timeSignature: timeSigs.length ? timeSigs.sort((a, b) => a.tick - b.tick)[0] : { numerator: 4, denominator: 4 },
      tempo: 60000000 / ((tempos.find((x) => x.tick === 0) || { uspq: 500000 }).uspq),
      tickToSec: map.toSec,
      secToTick: map.toTick,
    };
  }

  function tempoMap(tempos, ppq) {
    const sorted = tempos.slice().sort((a, b) => a.tick - b.tick);
    const segs = [{ tick: 0, sec: 0, spt: 0.5 / ppq }];
    for (const t of sorted) {
      const last = segs[segs.length - 1];
      const sec = last.sec + (t.tick - last.tick) * last.spt;
      const spt = Math.max(1, t.uspq) / 1e6 / ppq;
      if (t.tick === last.tick) { last.spt = spt; continue; }
      segs.push({ tick: t.tick, sec, spt });
    }
    const find = (key, v) => {
      let lo = 0;
      let hi = segs.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (segs[mid][key] <= v) lo = mid; else hi = mid - 1;
      }
      return segs[lo];
    };
    return {
      toSec: (tick) => { const s = find("tick", tick); return s.sec + (tick - s.tick) * s.spt; },
      toTick: (sec) => { const s = find("sec", sec); return s.tick + (sec - s.sec) / s.spt; },
    };
  }

  const GM_FAMILIES = ["ピアノ", "鍵盤打楽器", "オルガン", "ギター", "ベース", "弦楽器", "アンサンブル", "金管楽器",
    "サックス・リード", "フルート・笛", "シンセリード", "シンセパッド", "シンセ効果音", "民族楽器", "打楽器", "効果音"];
  const GM_NAMES = { 0: "ピアノ", 24: "ナイロン弦ギター", 25: "アコースティックギター", 26: "エレキギター", 32: "アコースティックベース",
    33: "エレキベース", 40: "バイオリン", 41: "ビオラ", 42: "チェロ", 52: "コーラス", 53: "ボイス", 56: "トランペット",
    57: "トロンボーン", 64: "ソプラノサックス", 65: "アルトサックス", 66: "テナーサックス", 67: "バリトンサックス", 71: "クラリネット",
    73: "フルート" };

  function gmLabel(program) {
    return GM_NAMES[program] || GM_FAMILIES[program >> 3] || "楽器";
  }

  const TIMBRES = ["piano", "mallet", "organ", "guitar", "bass", "bowed", "voice", "brass", "reed", "flute", "lead",
    "voice", "voice", "guitar", "mallet", "voice"];

  function timbreOf(program, drums) {
    if (drums) return "drums";
    if (program >= 29 && program <= 30) return "lead"; // overdriven / distorted guitar
    return TIMBRES[program >> 3] || "piano";
  }

  // ------------------------------------------------------------------------------------------ synthesis
  const mtof = (p) => 440 * Math.pow(2, (p - 69) / 12);

  // sustained instruments: waveform, filter cutoff (x f0), attack, sustain level, release, vibrato depth, level
  const SUSTAINED = {
    organ: { wave: "square", cut: 5, attack: 0.01, sustain: 1, release: 0.06, vib: 0, level: 0.13 },
    bowed: { wave: "sawtooth", cut: 3, attack: 0.09, sustain: 0.85, release: 0.18, vib: 0.004, level: 0.16 },
    voice: { wave: "triangle", cut: 4, attack: 0.06, sustain: 0.9, release: 0.15, vib: 0.005, level: 0.32 },
    brass: { wave: "sawtooth", cut: 4, attack: 0.035, sustain: 0.8, release: 0.1, vib: 0.002, level: 0.15, sweep: true },
    reed: { wave: "square", cut: 3.5, attack: 0.03, sustain: 0.85, release: 0.09, vib: 0.003, level: 0.13 },
    flute: { wave: "sine", cut: 8, attack: 0.06, sustain: 0.9, release: 0.12, vib: 0.006, level: 0.38 },
    lead: { wave: "sawtooth", cut: 6, attack: 0.01, sustain: 0.8, release: 0.12, vib: 0.003, level: 0.12 },
  };
  const PLUCKED = { guitar: { level: 0.85, release: 0.12 }, bass: { level: 1.0, release: 0.1 } };
  const STRUCK = { piano: { level: 0.55, release: 0.25 }, mallet: { level: 0.5, release: 0.3 } };

  let shared = null; // one AudioContext for every player on the page
  const players = new Set();

  function audio() {
    if (!shared) {
      const AC = global.AudioContext || global.webkitAudioContext;
      if (!AC) throw new MidiError("このブラウザは Web Audio に対応していないため再生できません");
      const ctx = new AC({ latencyHint: "interactive" });
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -14;
      comp.knee.value = 12;
      comp.ratio.value = 4;
      comp.attack.value = 0.004;
      comp.release.value = 0.2;
      comp.connect(ctx.destination);
      const noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
      const nd = noise.getChannelData(0);
      for (let i = 0; i < nd.length; i++) nd[i] = Math.random() * 2 - 1;
      shared = { ctx, out: comp, noise, buffers: new Map() };
    }
    return shared;
  }

  function pluckBuffer(a, pitch, kind) {
    const key = `${kind}:${pitch}`;
    if (a.buffers.has(key)) return a.buffers.get(key);
    const sr = a.ctx.sampleRate;
    const f = mtof(pitch);
    const n = Math.max(2, Math.floor(sr / f - 0.5));
    const period = sr / (n + 0.5); // the averaging filter adds half a sample of delay
    const bass = kind === "bass";
    const dur = bass ? 3.2 : 2.6;
    const len = Math.ceil(sr * dur);
    const y = new Float32Array(len);
    // initial string shape: a triangle peaking at the plucking point (strong fundamental, harmonics falling
    // as 1/k^2) plus a little low-passed noise for the attack
    const bright = bass ? 0.25 : Math.min(0.7, 0.3 + (pitch - 40) * 0.008);
    const beta = bass ? 0.22 : 0.16;
    const mix = bass ? 0.15 : 0.3;
    let lp = 0;
    let mean = 0;
    for (let i = 0; i < n; i++) {
      const x = i / n;
      const tri = x < beta ? x / beta : (1 - x) / (1 - beta);
      lp += bright * (Math.random() * 2 - 1 - lp);
      y[i] = (1 - mix) * tri + mix * lp;
      mean += y[i];
    }
    mean /= n;
    for (let i = 0; i < n; i++) y[i] -= mean;
    const t60 = bass ? 2.8 : Math.max(0.7, 3.4 - (pitch - 40) * 0.055);
    const rho = Math.pow(0.001, 1 / (t60 * period));
    for (let i = n; i < len; i++) y[i] = rho * 0.5 * (y[i - n] + y[i - n - 1 < 0 ? 0 : i - n - 1]);
    finish(y, sr, 0.004);
    const buf = a.ctx.createBuffer(1, len, sr);
    buf.copyToChannel(y, 0);
    const out = { buffer: buf, rate: f / period };
    a.buffers.set(key, out);
    return out;
  }

  function struckBuffer(a, pitch, kind) {
    const key = `${kind}:${pitch}`;
    if (a.buffers.has(key)) return a.buffers.get(key);
    const sr = a.ctx.sampleRate;
    const f = mtof(pitch);
    const mallet = kind === "mallet";
    const dur = mallet ? 1.6 : Math.max(1.5, 4.0 - (pitch - 36) * 0.04);
    const len = Math.ceil(sr * dur);
    const y = new Float32Array(len);
    const ratios = mallet ? [1, 3.9, 9.2] : null;
    const count = mallet ? 3 : Math.max(1, Math.min(10, Math.floor(sr / 2.2 / f)));
    const inharm = 0.00018;
    for (let k = 1; k <= count; k++) {
      const fk = mallet ? f * ratios[k - 1] : k * f * Math.sqrt(1 + inharm * k * k);
      if (fk >= sr / 2.1) break;
      const amp = mallet ? [1, 0.25, 0.08][k - 1] : (1 / Math.pow(k, 1.25)) * (k === 1 ? 1 : 0.8);
      const decay = mallet ? (2.2 + k * 2.5) : (0.55 + 0.32 * k) * (0.55 + f / 700);
      const w = 2 * Math.PI * fk / sr;
      const c = Math.cos(w);
      const s = Math.sin(w);
      const damp = Math.exp(-decay / sr);
      let re = amp; // a decaying rotating phasor: im = amp * e^(-decay t) * sin(2 pi fk t)
      let im = 0;
      for (let i = 0; i < len; i++) {
        const nre = (re * c - im * s) * damp;
        im = (re * s + im * c) * damp;
        re = nre;
        y[i] += im;
      }
    }
    finish(y, sr, 0.003);
    const buf = a.ctx.createBuffer(1, len, sr);
    buf.copyToChannel(y, 0);
    const out = { buffer: buf, rate: 1 };
    a.buffers.set(key, out);
    return out;
  }

  /** Normalize to a peak of 0.5 with a short fade-in and a fade-out at the end. */
  function finish(y, sr, fadeIn) {
    let peak = 0;
    for (let i = 0; i < y.length; i++) peak = Math.max(peak, Math.abs(y[i]));
    const g = peak > 0 ? 0.5 / peak : 0;
    const fi = Math.max(1, Math.floor(sr * fadeIn));
    const fo = Math.floor(sr * 0.05);
    for (let i = 0; i < y.length; i++) {
      let e = g;
      if (i < fi) e *= i / fi;
      if (i > y.length - fo) e *= (y.length - i) / fo;
      y[i] *= e;
    }
  }

  const DRUMS = {
    35: "kick", 36: "kick", 37: "stick", 38: "snare", 39: "clap", 40: "snare",
    41: "tom1", 43: "tom1", 45: "tom2", 47: "tom2", 48: "tom3", 50: "tom3",
    42: "hat", 44: "pedal", 46: "open", 49: "crash", 52: "crash", 55: "crash", 57: "crash",
    51: "ride", 53: "ride", 59: "ride",
  };

  /** Schedules one drum stroke; returns its nodes. */
  function drum(a, dest, pitch, t, amp) {
    const ctx = a.ctx;
    const kind = DRUMS[pitch] || "click";
    const nodes = [];
    const env = (gain, peak, decay, attack = 0.001) => {
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak), t + attack);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + attack + decay);
    };
    const noise = (type, freq, q, peak, decay) => {
      const src = ctx.createBufferSource();
      src.buffer = a.noise;
      const filt = ctx.createBiquadFilter();
      filt.type = type;
      filt.frequency.value = freq;
      filt.Q.value = q;
      const g = ctx.createGain();
      env(g, peak, decay);
      src.connect(filt).connect(g).connect(dest);
      src.start(t, Math.random() * 0.5);
      src.stop(t + decay + 0.05);
      nodes.push(src);
      return src;
    };
    const tone = (type, f0, f1, sweep, peak, decay) => {
      const osc = ctx.createOscillator();
      osc.type = type;
      osc.frequency.setValueAtTime(f0, t);
      osc.frequency.exponentialRampToValueAtTime(f1, t + sweep);
      const g = ctx.createGain();
      env(g, peak, decay);
      osc.connect(g).connect(dest);
      osc.start(t);
      osc.stop(t + decay + 0.05);
      nodes.push(osc);
    };
    switch (kind) {
      case "kick": tone("sine", 150, 45, 0.12, 1.1 * amp, 0.35); noise("lowpass", 900, 0.7, 0.15 * amp, 0.02); break;
      case "snare": noise("bandpass", 1900, 0.8, 0.7 * amp, 0.17); tone("triangle", 230, 170, 0.05, 0.35 * amp, 0.09); break;
      case "stick": noise("bandpass", 3200, 2, 0.5 * amp, 0.04); break;
      case "clap": noise("bandpass", 1300, 1.2, 0.6 * amp, 0.12); break;
      case "hat": noise("highpass", 7500, 0.7, 0.32 * amp, 0.045); break;
      case "pedal": noise("highpass", 7000, 0.7, 0.22 * amp, 0.035); break;
      case "open": noise("highpass", 7000, 0.7, 0.3 * amp, 0.32); break;
      case "crash": noise("highpass", 4200, 0.6, 0.42 * amp, 1.3); break;
      case "ride": noise("bandpass", 6500, 1.0, 0.28 * amp, 0.7); tone("sine", 1250, 1200, 0.1, 0.05 * amp, 0.5); break;
      case "tom1": tone("sine", 140, 85, 0.18, 0.9 * amp, 0.35); break;
      case "tom2": tone("sine", 190, 120, 0.16, 0.85 * amp, 0.32); break;
      case "tom3": tone("sine", 260, 170, 0.14, 0.8 * amp, 0.28); break;
      default: noise("bandpass", 3000, 1, 0.3 * amp, 0.05);
    }
    return nodes;
  }

  // ------------------------------------------------------------------------------------------ player
  class Player {
    constructor() {
      this.song = null;
      this.speed = 1;
      this.volume = 0.8;
      this.pos = 0; // seconds of the song (speed 1) while stopped or paused
      this.playing = false;
      this.muted = new Set();
      this.voices = [];
      this.listeners = new Set();
      this.timer = null;
      this.gains = [];
      this.master = null;
      players.add(this);
    }

    on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }

    emit(type) { for (const fn of this.listeners) { try { fn(type, this); } catch (e) { /* listener errors stay local */ } } }

    load(song) {
      this.stop();
      this.song = song;
      this.pos = 0;
      this.muted = new Set();
      this.gains = [];
      this.emit("load");
    }

    get duration() { return this.song ? this.song.duration : 0; }

    position() {
      if (!this.playing) return this.pos;
      const a = audio();
      return Math.max(this.anchorPos, this.anchorPos + (a.ctx.currentTime - this.anchorTime) * this.speed);
    }

    /** Playback position in quarter notes from the start of the song. */
    quarters(sec = this.position()) {
      return this.song ? this.song.secToTick(sec) / this.song.ppq : 0;
    }

    async play() {
      if (!this.song || this.playing) return;
      const a = audio();
      if (a.ctx.state === "suspended") await a.ctx.resume();
      for (const other of players) if (other !== this && other.playing) other.pause();
      if (!this.master) {
        this.master = a.ctx.createGain();
        this.master.connect(a.out);
      }
      this.master.gain.value = this.volume * this.volume;
      this.gains = this.song.parts.map((p, i) => {
        const g = this.gains[i] || a.ctx.createGain();
        if (!this.gains[i]) g.connect(this.master);
        g.gain.value = this.muted.has(i) ? 0 : 1;
        return g;
      });
      this.prepare();
      if (this.pos >= this.duration - 0.05) this.pos = 0;
      this.start(this.pos);
      this.emit("play");
    }

    /** Builds the sampled timbres the song needs (a few milliseconds per pitch, once). */
    prepare() {
      const a = audio();
      const seen = new Set();
      for (const n of this.song.notes) {
        const t = this.song.parts[n.part].timbre;
        const key = `${t}:${n.pitch}`;
        if (seen.has(key)) continue;
        seen.add(key);
        if (PLUCKED[t]) pluckBuffer(a, n.pitch, t);
        else if (STRUCK[t]) struckBuffer(a, n.pitch, t);
      }
    }

    start(pos) {
      const a = audio();
      this.anchorTime = a.ctx.currentTime + START_DELAY;
      this.anchorPos = pos;
      this.next = this.firstNote(pos);
      this.playing = true;
      clearInterval(this.timer);
      this.timer = setInterval(() => this.schedule(), TICK_MS);
      this.schedule();
    }

    firstNote(pos) {
      const notes = this.song.notes;
      let lo = 0;
      let hi = notes.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (notes[mid].start < pos - 1e-6) lo = mid + 1; else hi = mid;
      }
      return lo;
    }

    schedule() {
      if (!this.playing) return;
      const a = audio();
      const now = a.ctx.currentTime;
      // background tabs may run timers only once a second: schedule further ahead there
      const ahead = typeof document !== "undefined" && document.hidden ? HIDDEN_LOOKAHEAD : LOOKAHEAD;
      const horizon = this.anchorPos + (now + ahead - this.anchorTime) * this.speed;
      const notes = this.song.notes;
      while (this.next < notes.length && notes[this.next].start < horizon) {
        const n = notes[this.next++];
        if (this.muted.has(n.part)) continue;
        const t0 = Math.max(now, this.anchorTime + (n.start - this.anchorPos) / this.speed);
        const t1 = Math.max(t0 + 0.02, this.anchorTime + (n.end - this.anchorPos) / this.speed);
        this.voice(n, t0, t1);
      }
      if (this.voices.length > 64) this.voices = this.voices.filter((v) => v.until > now);
      if (this.position() >= this.duration + 0.4) {
        this.halt();
        this.pos = 0;
        this.emit("end");
      }
    }

    voice(n, t0, t1) {
      const a = audio();
      const ctx = a.ctx;
      const part = this.song.parts[n.part];
      const dest = this.gains[n.part];
      const amp = Math.pow(n.vel / 127, 1.5);
      const t = part.timbre;
      if (t === "drums") {
        const nodes = drum(a, dest, n.pitch, t0, amp);
        this.voices.push({ nodes, gain: null, until: t0 + 1.5 });
        return;
      }
      const g = ctx.createGain();
      g.connect(dest);
      if (PLUCKED[t] || STRUCK[t]) {
        const spec = PLUCKED[t] || STRUCK[t];
        const b = PLUCKED[t] ? pluckBuffer(a, n.pitch, t) : struckBuffer(a, n.pitch, t);
        const src = ctx.createBufferSource();
        src.buffer = b.buffer;
        src.playbackRate.value = b.rate;
        const level = spec.level * amp;
        g.gain.setValueAtTime(level, t0);
        g.gain.setTargetAtTime(0, t1, spec.release / 3);
        src.connect(g);
        const until = Math.min(t0 + b.buffer.duration / b.rate, t1 + spec.release * 2.5);
        src.start(t0);
        src.stop(until);
        this.voices.push({ nodes: [src], gain: g, until });
        return;
      }
      const spec = SUSTAINED[t] || SUSTAINED.voice;
      const f = mtof(n.pitch);
      const osc = ctx.createOscillator();
      osc.type = spec.wave;
      osc.frequency.value = f;
      const nodes = [osc];
      if (spec.vib) {
        const lfo = ctx.createOscillator();
        lfo.frequency.value = 5.2;
        const depth = ctx.createGain();
        depth.gain.setValueAtTime(0, t0);
        depth.gain.linearRampToValueAtTime(f * spec.vib, t0 + 0.3);
        lfo.connect(depth).connect(osc.frequency);
        lfo.start(t0);
        lfo.stop(t1 + spec.release * 3);
        nodes.push(lfo);
      }
      const filt = ctx.createBiquadFilter();
      filt.type = "lowpass";
      filt.Q.value = 0.8;
      const cut = Math.min(f * spec.cut, 12000);
      if (spec.sweep) {
        filt.frequency.setValueAtTime(cut * 0.35, t0);
        filt.frequency.exponentialRampToValueAtTime(cut, t0 + 0.06);
      } else {
        filt.frequency.value = cut;
      }
      const level = spec.level * amp * (n.pitch < 48 ? 1.2 : 1);
      const attackEnd = Math.min(t0 + spec.attack, t1);
      g.gain.setValueAtTime(0, t0);
      g.gain.linearRampToValueAtTime(level, attackEnd);
      if (t1 > attackEnd + 0.01) g.gain.setTargetAtTime(level * spec.sustain, attackEnd, 0.12);
      g.gain.setTargetAtTime(0, t1, spec.release / 3);
      osc.connect(filt).connect(g);
      const until = t1 + spec.release * 3;
      osc.start(t0);
      osc.stop(until);
      this.voices.push({ nodes, gain: g, until });
    }

    /** Stops scheduling and silences everything that sounds or is scheduled. */
    halt() {
      clearInterval(this.timer);
      this.timer = null;
      const wasPlaying = this.playing;
      if (wasPlaying) this.pos = Math.min(this.position(), this.duration);
      this.playing = false;
      if (!shared) return;
      const now = shared.ctx.currentTime;
      for (const v of this.voices) {
        try {
          if (v.gain) {
            v.gain.gain.cancelScheduledValues(now);
            v.gain.gain.setTargetAtTime(0, now, 0.012);
          }
          for (const node of v.nodes) node.stop(now + 0.08);
        } catch (e) { /* already stopped */ }
      }
      this.voices = [];
    }

    pause() {
      if (!this.playing) return;
      this.halt();
      this.emit("pause");
    }

    stop() {
      this.halt();
      this.pos = 0;
      this.emit("stop");
    }

    seek(sec) {
      const pos = Math.max(0, Math.min(this.duration, sec));
      if (this.playing) {
        this.halt();
        this.start(pos);
      } else {
        this.pos = pos;
      }
      this.emit("seek");
    }

    setSpeed(speed) {
      const s = Math.max(0.25, Math.min(2, Number(speed) || 1));
      if (this.playing) {
        const pos = this.position();
        this.halt();
        this.speed = s;
        this.start(pos);
      } else {
        this.speed = s;
      }
      this.emit("speed");
    }

    setVolume(v) {
      this.volume = Math.max(0, Math.min(1, Number(v)));
      if (this.master) this.master.gain.setTargetAtTime(this.volume * this.volume, audio().ctx.currentTime, 0.02);
    }

    setMuted(index, muted) {
      if (muted) this.muted.add(index); else this.muted.delete(index);
      const g = this.gains[index];
      if (g) g.gain.setTargetAtTime(muted ? 0 : 1, audio().ctx.currentTime, 0.015);
      this.emit("mute");
    }

    destroy() {
      this.halt();
      if (this.master) { try { this.master.disconnect(); } catch (e) { /* ignore */ } }
      this.listeners.clear();
      players.delete(this);
    }
  }

  // ------------------------------------------------------------------------------------------ score cursor
  /**
   * Moves an OpenSheetMusicDisplay cursor to the last entry at or before ``quarters``; with ``scroll``,
   * scrolls the page when the cursor leaves the visible area (below ``top`` pixels).
   */
  function followCursor(osmd, quarters, scroll, top = 70) {
    const c = osmd && osmd.cursor;
    if (!c || !c.iterator) return false;
    try {
      if (c.hidden) c.show();
      const target = quarters / 4 + 1e-6; // OSMD time stamps count whole notes
      if (c.iterator.currentTimeStamp.RealValue > target) c.reset();
      for (let guard = 0; guard < 4096; guard++) {
        const it = c.iterator.clone();
        it.moveToNext();
        if (it.EndReached || it.currentTimeStamp.RealValue > target) break;
        c.next();
      }
      const el = c.cursorElement;
      if (scroll && el && el.getBoundingClientRect) {
        const r = el.getBoundingClientRect();
        const vh = global.innerHeight || 800;
        if (r.height && (r.top < top || r.bottom > vh - 20)) {
          const y = (global.scrollY || 0) + r.top - top - Math.max(0, (vh - top - r.height) / 3);
          global.scrollTo({ top: Math.max(0, y), behavior: "smooth" });
        }
      }
      return true;
    } catch (e) {
      return false;
    }
  }

  function hideCursor(osmd) {
    try {
      if (osmd && osmd.cursor) { osmd.cursor.reset(); osmd.cursor.hide(); }
    } catch (e) { /* not rendered */ }
  }

  // ------------------------------------------------------------------------------------------ controls
  function el(tag, props, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v == null || v === false) continue;
      if (k === "class") e.className = v;
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const k of kids) if (k != null) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
    return e;
  }

  function fmt(sec) {
    sec = Math.max(0, Math.floor(sec + 1e-6));
    return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
  }

  /**
   * Player controls in ``root``.
   * options: source (URL, ArrayBuffer or a function returning a Promise of one), getOsmd (() => OSMD or null),
   *          label (heading text), follow (initial state of "follow the score", default true when getOsmd is given).
   * Returns { player, destroy() }.
   */
  function mount(root, options = {}) {
    const player = new Player();
    const hasScore = typeof options.getOsmd === "function";
    const playBtn = el("button", { type: "button", class: "mp-play", disabled: true, "aria-label": "再生" }, "▶");
    const stopBtn = el("button", { type: "button", class: "mp-stop ghost", disabled: true, "aria-label": "停止" }, "■");
    const seek = el("input", { type: "range", class: "mp-seek", min: "0", max: "1", step: "0.01", value: "0",
      disabled: true, "aria-label": "再生位置" });
    const time = el("span", { class: "mp-time" }, "0:00 / 0:00");
    const speed = el("select", { class: "mp-speed", "aria-label": "再生速度" });
    for (const s of [0.5, 0.75, 1, 1.25]) speed.append(el("option", { value: String(s), selected: s === 1 }, `${Math.round(s * 100)}%`));
    const volume = el("input", { type: "range", class: "mp-volume", min: "0", max: "1", step: "0.05", value: "0.8",
      "aria-label": "音量" });
    const follow = el("input", { type: "checkbox" });
    follow.checked = hasScore && options.follow !== false;
    const parts = el("div", { class: "mp-parts" });
    const status = el("span", { class: "mp-status" }, "MIDI を読み込んでいます…");
    root.classList.add("midi-player");
    root.replaceChildren(
      el("div", { class: "mp-row" },
        options.label ? el("strong", { class: "mp-label" }, options.label) : null,
        playBtn, stopBtn, seek, time),
      el("div", { class: "mp-row mp-sub" },
        el("label", {}, "速さ ", speed),
        el("label", {}, "音量 ", volume),
        hasScore ? el("label", {}, follow, " 楽譜を追う") : null,
        status),
      parts);

    let raf = 0;
    let dragging = false;
    let destroyed = false;
    const osmd = () => (hasScore ? options.getOsmd() : null);

    const render = () => {
      const d = player.duration;
      const p = player.position();
      if (!dragging) seek.value = String(Math.min(p, d));
      time.textContent = `${fmt(p)} / ${fmt(d)}`;
      playBtn.textContent = player.playing ? "❚❚" : "▶";
      playBtn.setAttribute("aria-label", player.playing ? "一時停止" : "再生");
      playBtn.classList.toggle("on", player.playing);
    };
    const loop = () => {
      raf = 0;
      if (destroyed) return;
      render();
      if (player.playing) {
        if (follow.checked) {  // keep the cursor below a sticky player
          const box = root.getBoundingClientRect();
          const sticky = getComputedStyle(root).position === "sticky";
          followCursor(osmd(), player.quarters(), true, sticky ? Math.max(70, box.bottom + 8) : 70);
        }
        raf = requestAnimationFrame(loop);
      }
    };
    const kick = () => { if (!raf) raf = requestAnimationFrame(loop); };

    player.on((type) => {
      if (type === "end" || type === "stop") {
        hideCursor(osmd());
        status.textContent = "";
      }
      if (type === "seek" && !player.playing && follow.checked && player.position() > 0) {
        followCursor(osmd(), player.quarters(), false);
      }
      render();
      kick();
    });

    playBtn.addEventListener("click", async () => {
      try {
        if (player.playing) player.pause();
        else {
          status.textContent = "";
          await player.play();
        }
      } catch (e) {
        status.textContent = e.message || String(e);
      }
    });
    stopBtn.addEventListener("click", () => player.stop());
    seek.addEventListener("input", () => { dragging = true; time.textContent = `${fmt(Number(seek.value))} / ${fmt(player.duration)}`; });
    seek.addEventListener("change", () => { dragging = false; player.seek(Number(seek.value)); });
    speed.addEventListener("change", () => player.setSpeed(Number(speed.value)));
    volume.addEventListener("input", () => player.setVolume(Number(volume.value)));
    follow.addEventListener("change", () => { if (!follow.checked) hideCursor(osmd()); });

    const load = async () => {
      let src = options.source;
      if (typeof src === "function") src = await src();
      if (typeof src === "string") {
        const r = await fetch(src);
        if (!r.ok) throw new Error(`MIDI を読み込めませんでした（HTTP ${r.status}）`);
        src = await r.arrayBuffer();
      }
      if (destroyed) return;
      const song = parse(src);
      player.load(song);
      seek.max = String(Math.max(0.01, song.duration));
      parts.replaceChildren(...song.parts.map((p, i) => {
        const cb = el("input", { type: "checkbox" });
        cb.checked = true;
        const chip = el("label", { class: "mp-part on", title: "チェックを外すとこのパートを消音します" }, cb, p.name);
        cb.addEventListener("change", () => { player.setMuted(i, !cb.checked); chip.classList.toggle("on", cb.checked); });
        return chip;
      }));
      parts.hidden = song.parts.length < 2;
      playBtn.disabled = stopBtn.disabled = seek.disabled = !song.notes.length;
      status.textContent = song.notes.length ? "" : "音符がありません";
      render();
    };
    load().catch((e) => { if (!destroyed) status.textContent = e.message || String(e); });

    return {
      player,
      destroy() {
        destroyed = true;
        if (raf) cancelAnimationFrame(raf);
        if (player.playing) hideCursor(osmd());
        player.destroy();
        root.replaceChildren();
        root.classList.remove("midi-player");
      },
    };
  }

  global.MsmMidi = { parse, Player, mount, followCursor, MidiError, timbreOf };
})(typeof window !== "undefined" ? window : globalThis);
