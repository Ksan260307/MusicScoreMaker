"""MusicXML 4.0 (partwise) export.

Encoding decisions:
* divisions = 12 per quarter note (the score's tick grid).
* Octave-transposing instruments (guitar, bass, baritone ukulele) are written at
  sounding pitch with an octave clef (clef-octave-change -1); real transposing
  instruments (B♭/E♭) are written at written pitch in the written key with
  <transpose> giving the interval back to concert pitch.
* staff + TAB: one part with two staves; the notes are written for each staff
  (<backup> in between). TAB notes carry <technical><string>/<fret>.
* Drums: percussion clef, <unpitched> display positions and one score-instrument
  per drum sound (General MIDI channel 10).
* Chord charts: one slash per beat plus <harmony> (with <frame> diagrams for
  guitar / ukulele).
"""

from __future__ import annotations

import bisect
import datetime as _dt
import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ..model import DRUM_GM_NOTES, QChord
from ..theory import CHORD_QUALITIES, Chord, Key
from .model import ChordShape, Event, Score, ScorePart, Staff
from .notation import AccidentalState, MeterContext, Piece, chord_root_spelling, layout_voice, spell_pitch

DIVISIONS = 12
DOCTYPE = ('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
           '"http://www.musicxml.org/dtds/partwise.dtd">')

CLEFS = {
    "treble": ("G", 2, 0), "bass": ("F", 4, 0), "treble_8vb": ("G", 2, -1), "bass_8vb": ("F", 4, -1),
    "alto": ("C", 3, 0), "percussion": ("percussion", None, 0), "tab": ("TAB", 5, 0), "slash": ("G", 2, 0),
}
# drum id -> (display step, display octave, notehead)
DRUM_DISPLAY = {
    "kick": ("F", 4, None), "snare": ("C", 5, None), "hihat": ("G", 5, "x"), "hihat_open": ("G", 5, "circle-x"),
    "crash": ("A", 5, "x"), "ride": ("F", 5, "x"), "tom_high": ("E", 5, None), "tom_mid": ("D", 5, None),
    "tom_low": ("A", 4, None),
}
DRUM_NAMES = {"kick": "Bass Drum", "snare": "Snare", "hihat": "Hi-Hat Closed", "hihat_open": "Hi-Hat Open",
              "crash": "Crash Cymbal", "ride": "Ride Cymbal", "tom_high": "High Tom", "tom_mid": "Mid Tom",
              "tom_low": "Floor Tom"}
DYNAMIC_MARKS = {"pp": 42, "p": 54, "mp": 66, "mf": 80, "f": 96, "ff": 110}  # dynamic -> MIDI velocity
_DIATONIC = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 5, 9: 5, 10: 6, 11: 6}
_ACC = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}


def syllabify(lyrics: dict[int, str]) -> dict[int, tuple[str, str]]:
    """tick -> (syllabic, text). A syllable ending in '-' continues the word into the next one ("hel-", "lo")."""
    out: dict[int, tuple[str, str]] = {}
    joined = False  # the previous syllable ended with '-'
    for tick in sorted(lyrics):
        raw = str(lyrics[tick])
        cont = raw.endswith("-") and len(raw) > 1
        text = raw.rstrip("-") if cont else raw
        if joined:
            syllabic = "middle" if cont else "end"
        else:
            syllabic = "begin" if cont else "single"
        joined = cont
        out[tick] = (syllabic, text)
    return out


def _sub(parent: ET.Element, tag: str, _text=None, **attrs) -> ET.Element:
    el = ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})
    if _text is not None:
        el.text = str(_text)
    return el


def written_shift(part: ScorePart) -> int:
    """Semitones from sounding to written pitch in the file (0 for octave-clef instruments)."""
    inst = part.instrument
    if part.notation in ("percussion", "chords") or inst.written_offset % 12 == 0 and inst.clef.endswith("8vb"):
        return 0
    return inst.written_offset


def _chord_at(chart: list[QChord], starts: list[int], tick: int) -> Chord | None:
    i = bisect.bisect_right(starts, tick) - 1
    if i < 0:
        return None
    c = chart[i]
    return c.chord if tick < c.tick + c.dur else None


class _PartWriter:
    def __init__(self, score: Score, part: ScorePart, index: int, channel: int):
        self.score = score
        self.part = part
        self.pid = f"P{index + 1}"
        self.channel = channel
        self.meter = MeterContext.of(score.time_signature)
        self.shift = written_shift(part)
        self.written_key = part.key.transpose(self.shift) if self.shift else part.key
        # chords used for spelling (whole chart, in written pitch) and chords shown on this part
        spell_shift = part.config.transpose + self.shift
        self.spell_chart = [QChord(c.tick, c.dur, None if c.chord is None else c.chord.transpose(spell_shift))
                            for c in score.chords]
        self.spell_starts = [c.tick for c in self.spell_chart]
        self.shown = sorted(part.chords, key=lambda c: c.tick)
        self.drums_used = sorted({d for v in part.voices for e in v.events for d in e.drums},
                                 key=lambda d: DRUM_GM_NOTES[d])
        self.lyrics = syllabify(part.lyrics)

    # ------------------------------------------------------------------ part list
    def score_part(self, part_list: ET.Element) -> None:
        p, inst = self.part, self.part.instrument
        sp = _sub(part_list, "score-part", id=self.pid)
        _sub(sp, "part-name", p.name)
        if inst.transposition_name and self.shift:
            _sub(sp, "part-name-display").append(_text_el("display-text", f"{p.name} {inst.transposition_name}"))
        if p.is_percussion:
            for d in self.drums_used:
                si = _sub(sp, "score-instrument", id=f"{self.pid}-I{DRUM_GM_NOTES[d] + 1}")
                _sub(si, "instrument-name", DRUM_NAMES[d])
            for d in self.drums_used:
                mi = _sub(sp, "midi-instrument", id=f"{self.pid}-I{DRUM_GM_NOTES[d] + 1}")
                _sub(mi, "midi-channel", 10)
                _sub(mi, "midi-unpitched", DRUM_GM_NOTES[d] + 1)
        else:
            si = _sub(sp, "score-instrument", id=f"{self.pid}-I1")
            _sub(si, "instrument-name", inst.name)
            mi = _sub(sp, "midi-instrument", id=f"{self.pid}-I1")
            _sub(mi, "midi-channel", self.channel)
            _sub(mi, "midi-program", inst.gm_program + 1)

    # ------------------------------------------------------------------ measures
    def write(self, root: ET.Element, first: bool) -> None:
        part_el = _sub(root, "part", id=self.pid)
        n_measures = self.score.measure_count
        layouts = []
        for v in self.part.voices:
            primary = v is next(x for x in self.part.voices if x.staff == v.staff)
            layouts.append((v, layout_voice(v.events, self.meter, n_measures, fill_empty=primary)))
        shown_by_measure: dict[int, list[QChord]] = {}
        for c in self.shown:
            if c.tick < n_measures * self.meter.bar:
                shown_by_measure.setdefault(c.tick // self.meter.bar, []).append(c)
        bar = self.meter.bar
        texts: dict[int, list[tuple[int, str]]] = {}
        for tick, text in self.part.directions:
            if 0 <= tick < n_measures * bar:
                texts.setdefault(tick // bar, []).append((tick % bar, text))
        sections: dict[int, list] = {}
        for s in self.score.sections:
            if 0 <= s.tick < n_measures * bar:
                sections.setdefault(s.tick // bar, []).append(s)
        dynamic = ""
        for m in range(n_measures):
            meas = _sub(part_el, "measure", number=m + 1)
            if m == 0:
                self._attributes(meas)
                self._tempo(meas, first, texts.setdefault(0, []))
            for s in sections.get(m, []):
                if first and s.name:
                    self._direction(meas, s.tick % bar, rehearsal=s.name)
                if s.dynamic in DYNAMIC_MARKS and s.dynamic != dynamic and self.part.notation != "chords":
                    dynamic = s.dynamic
                    self._direction(meas, s.tick % bar, dynamic=s.dynamic)
            for offset, text in texts.get(m, []):
                self._direction(meas, offset, words=text)
            states = {s: AccidentalState(self.written_key) for s in range(1, len(self.part.staves) + 1)}
            written_voice = False
            for v, layout in layouts:
                pieces = layout[m]
                if not pieces:
                    continue
                if written_voice:
                    b = _sub(meas, "backup")
                    _sub(b, "duration", self.meter.bar)
                harmonies = shown_by_measure.get(m, []) if not written_voice else []
                self._voice(meas, v, pieces, states[v.staff], harmonies)
                written_voice = True
            if m == n_measures - 1:
                bl = _sub(meas, "barline", location="right")
                _sub(bl, "bar-style", "light-heavy")

    def _attributes(self, meas: ET.Element) -> None:
        p = self.part
        attrs = _sub(meas, "attributes")
        _sub(attrs, "divisions", DIVISIONS)
        if not p.is_percussion:
            key = _sub(attrs, "key")
            _sub(key, "fifths", self.written_key.fifths)
            _sub(key, "mode", self.written_key.mode)
        ts = self.score.time_signature
        t = _sub(attrs, "time")
        _sub(t, "beats", ts.numerator)
        _sub(t, "beat-type", ts.denominator)
        if len(p.staves) > 1:
            _sub(attrs, "staves", len(p.staves))
        for i, st in enumerate(p.staves, 1):
            sign, line, octave = CLEFS[st.kind]
            c = _sub(attrs, "clef", number=i) if len(p.staves) > 1 else _sub(attrs, "clef")
            _sub(c, "sign", sign)
            if line is not None:
                _sub(c, "line", line)
            if octave:
                _sub(c, "clef-octave-change", octave)
        for i, st in enumerate(p.staves, 1):
            if st.kind == "tab":
                self._staff_details(attrs, i, st)
            elif st.kind == "percussion":
                sd = _sub(attrs, "staff-details", number=i) if len(p.staves) > 1 else _sub(attrs, "staff-details")
                _sub(sd, "staff-lines", 5)
        if self.shift:
            tr = _sub(attrs, "transpose")
            semis = self.shift % 12
            _sub(tr, "diatonic", -_DIATONIC[semis])
            _sub(tr, "chromatic", -semis)
            if self.shift // 12:
                _sub(tr, "octave-change", -(self.shift // 12))

    def _staff_details(self, attrs: ET.Element, number: int, st: Staff) -> None:
        p = self.part
        sd = _sub(attrs, "staff-details", number=number) if len(p.staves) > 1 else _sub(attrs, "staff-details")
        _sub(sd, "staff-lines", st.lines)
        for i, pitch in enumerate(p.tuning.strings, 1):
            step, alter, octave = spell_pitch(pitch, Key(0))
            stt = _sub(sd, "staff-tuning", line=i)
            _sub(stt, "tuning-step", step)
            if alter:
                _sub(stt, "tuning-alter", alter)
            _sub(stt, "tuning-octave", octave)
        if p.capo:
            _sub(sd, "capo", p.capo)

    def _direction(self, meas: ET.Element, offset: int, *, words: str = "", rehearsal: str = "",
                   dynamic: str = "") -> None:
        """A text, rehearsal mark or dynamic at ``offset`` ticks into the measure (on the first staff)."""
        d = _sub(meas, "direction", placement="below" if dynamic else "above")
        dt = _sub(d, "direction-type")
        if rehearsal:
            _sub(dt, "rehearsal", rehearsal, enclosure="rectangle")
        elif dynamic:
            _sub(_sub(dt, "dynamics"), dynamic)
        else:
            _sub(dt, "words", words)
        if offset:
            _sub(d, "offset", offset)
        if len(self.part.staves) > 1:
            _sub(d, "staff", 1)
        if dynamic:
            _sub(d, "sound", dynamics=round(DYNAMIC_MARKS[dynamic] / 90 * 100, 2))

    def _tempo(self, meas: ET.Element, first: bool, texts: list[tuple[int, str]]) -> None:
        if first:
            ts = self.score.time_signature
            d = _sub(meas, "direction", placement="above")
            dt = _sub(d, "direction-type")
            met = _sub(dt, "metronome", parentheses="no")
            _sub(met, "beat-unit", "quarter")
            per = self.score.tempo
            if ts.is_compound:
                _sub(met, "beat-unit-dot")
                per = per / 1.5
            _sub(met, "per-minute", int(round(per)))
            _sub(d, "sound", tempo=round(self.score.tempo, 2))
            if self.score.swing:
                texts.append((0, "Swing"))

    # ------------------------------------------------------------------ notes
    def _voice(self, meas: ET.Element, voice, pieces: list[Piece], state: AccidentalState,
               harmonies: list[QChord]) -> None:
        hq = list(harmonies)
        for piece in pieces:
            while hq and hq[0].tick < piece.end:
                c = hq.pop(0)
                self._harmony(meas, c, max(0, c.tick - piece.start))
            self._piece(meas, voice, piece, state)

    def _piece(self, meas: ET.Element, voice, piece: Piece, state: AccidentalState) -> None:
        p = self.part
        staff_kind = p.staves[voice.staff - 1].kind
        multi = len(p.staves) > 1
        ev: Event | None = piece.event
        if ev is None:
            n = _sub(meas, "note")
            _sub(n, "rest", measure="yes") if piece.measure_rest else _sub(n, "rest")
            _sub(n, "duration", piece.dur)
            _sub(n, "voice", voice.number)
            self._value(n, piece)
            if multi:
                _sub(n, "staff", voice.staff)
            self._notations(n, piece, None, first=True)
            return
        if ev.drums:
            for i, d in enumerate(ev.drums):
                n = _sub(meas, "note")
                if i:
                    _sub(n, "chord")
                step, octave, head = DRUM_DISPLAY[d]
                up = _sub(n, "unpitched")
                _sub(up, "display-step", step)
                _sub(up, "display-octave", octave)
                _sub(n, "duration", piece.dur)
                self._ties(n, piece)
                _sub(n, "instrument", id=f"{self.pid}-I{DRUM_GM_NOTES[d] + 1}")
                _sub(n, "voice", voice.number)
                self._value(n, piece)
                if voice.stem:
                    _sub(n, "stem", voice.stem)
                ghost = d == "snare" and ev.velocity < 50
                if head or ghost:
                    _sub(n, "notehead", head or "normal", **({"parentheses": "yes"} if ghost else {}))
                if multi:
                    _sub(n, "staff", voice.staff)
                if i == 0:
                    self._beams(n, piece)
                self._notations(n, piece, None, first=i == 0)
            return
        chord = _chord_at(self.spell_chart, self.spell_starts, piece.start)
        tab = staff_kind == "tab"
        for i, pitch in enumerate(ev.pitches):
            n = _sub(meas, "note")
            if i:
                _sub(n, "chord")
            wp = pitch + self.shift
            step, alter, octave = spell_pitch(wp, self.written_key, chord)
            pe = _sub(n, "pitch")
            _sub(pe, "step", step)
            if alter:
                _sub(pe, "alter", alter)
            _sub(pe, "octave", octave)
            _sub(n, "duration", piece.dur)
            self._ties(n, piece)
            _sub(n, "voice", voice.number)
            self._value(n, piece)
            if not tab and not ev.slash:
                acc = state.accidental(step, alter, octave, tied=piece.tie_stop)
                if acc:
                    _sub(n, "accidental", acc)
            self._time_mod(n, piece)
            if ev.slash:
                _sub(n, "stem", "none")
                _sub(n, "notehead", "slash")
            elif voice.stem:
                _sub(n, "stem", voice.stem)
            if multi:
                _sub(n, "staff", voice.staff)
            if i == 0:
                self._beams(n, piece)
            fret = ev.frets[i] if (tab and ev.frets is not None and i < len(ev.frets)) else None
            self._notations(n, piece, fret, first=i == 0)
            if i == 0 and not tab and voice.staff == 1 and not piece.tie_stop and piece.start == ev.tick \
                    and ev.tick in self.lyrics:
                syllabic, text = self.lyrics[ev.tick]
                ly = _sub(n, "lyric", number=1)
                _sub(ly, "syllabic", syllabic)
                _sub(ly, "text", text)

    def _value(self, n: ET.Element, piece: Piece) -> None:
        if piece.type:
            _sub(n, "type", piece.type)
        for _ in range(piece.dots):
            _sub(n, "dot")
        if piece.event is None or piece.event.drums:
            self._time_mod(n, piece)

    @staticmethod
    def _time_mod(n: ET.Element, piece: Piece) -> None:
        if piece.tuplet:
            tm = _sub(n, "time-modification")
            _sub(tm, "actual-notes", piece.tuplet[0])
            _sub(tm, "normal-notes", piece.tuplet[1])

    @staticmethod
    def _ties(n: ET.Element, piece: Piece) -> None:
        if piece.tie_stop:
            _sub(n, "tie", type="stop")
        if piece.tie_start:
            _sub(n, "tie", type="start")

    @staticmethod
    def _beams(n: ET.Element, piece: Piece) -> None:
        for number, value in piece.beams:
            _sub(n, "beam", value, number=number)

    @staticmethod
    def _notations(n: ET.Element, piece: Piece, fret: tuple[int, int] | None, first: bool) -> None:
        items = []
        if piece.tie_stop:
            items.append(("tied", {"type": "stop"}))
        if piece.tie_start:
            items.append(("tied", {"type": "start"}))
        if first and piece.tuplet_start:
            items.append(("tuplet", {"type": "start", "bracket": "yes"}))
        if first and piece.tuplet_stop:
            items.append(("tuplet", {"type": "stop"}))
        if not items and fret is None:
            return
        nt = _sub(n, "notations")
        for tag, attrs in items:
            _sub(nt, tag, **attrs)
        if fret is not None:
            tech = _sub(nt, "technical")
            _sub(tech, "string", fret[0])
            _sub(tech, "fret", fret[1])

    # ------------------------------------------------------------------ harmony
    def _harmony(self, meas: ET.Element, qc: QChord, offset: int) -> None:
        p = self.part
        key = self.written_key
        chord = qc.chord.transpose(self.shift) if (qc.chord is not None and self.shift) else qc.chord
        shape = None
        if chord is not None and p.show_diagrams:
            shape = p.shapes.get(qc.chord.symbol(p.key))
        h = _sub(meas, "harmony", print_frame="yes" if shape else "no")
        if chord is None:
            r = _sub(h, "root")
            _sub(r, "root-step", "C")
            _sub(h, "kind", "none", text="N.C.")
        else:
            step, alter = chord_root_spelling(chord, key)
            r = _sub(h, "root")
            _sub(r, "root-step", step)
            if alter:
                _sub(r, "root-alter", alter)
            info = CHORD_QUALITIES[chord.quality]
            _sub(h, "kind", info.musicxml_kind, text=info.suffix)
            if chord.bass is not None:
                bstep, balter = key.spell(chord.bass)
                b = _sub(h, "bass")
                _sub(b, "bass-step", bstep)
                if balter:
                    _sub(b, "bass-alter", balter)
            for value, alt in _degrees(chord.quality):
                d = _sub(h, "degree")
                _sub(d, "degree-value", value)
                _sub(d, "degree-alter", alt)
                _sub(d, "degree-type", "add")
            if shape is not None:
                self._frame(h, shape)
        if offset:
            _sub(h, "offset", offset)

    def _frame(self, h: ET.Element, shape: ChordShape) -> None:
        n = len(shape.frets)
        fr = _sub(h, "frame")
        _sub(fr, "frame-strings", n)
        fretted = [f for f in shape.frets if f > 0]
        hi = max(fretted, default=0)
        lo = min(fretted, default=1)
        first_fret = lo if hi > 4 else 1
        _sub(fr, "frame-frets", max(4, hi - first_fret + 1))
        if first_fret > 1:
            _sub(fr, "first-fret", first_fret)
        barre = shape.barre
        for i, f in enumerate(shape.frets):
            if f < 0:
                continue
            string = n - i
            fn = _sub(fr, "frame-note")
            _sub(fn, "string", string)
            _sub(fn, "fret", f)
            if barre and f == barre[0] and string in (barre[1], barre[2]):
                _sub(fn, "barre", type="start" if string == barre[1] else "stop")


def _degrees(quality: str) -> list[tuple[int, int]]:
    if quality == "add9":
        return [(9, 0)]
    if quality == "7sus4":
        return [(7, -1)]
    return []


def _text_el(tag: str, text: str) -> ET.Element:
    el = ET.Element(tag)
    el.text = text
    return el


def to_musicxml(score: Score) -> str:
    """The score as a MusicXML 4.0 partwise document (string)."""
    root = ET.Element("score-partwise", version="4.0")
    work = _sub(root, "work")
    _sub(work, "work-title", score.title or "Untitled")
    ident = _sub(root, "identification")
    if score.composer:
        _sub(ident, "creator", score.composer, type="composer")
    if score.arranger:
        _sub(ident, "creator", score.arranger, type="arranger")
    enc = _sub(ident, "encoding")
    _sub(enc, "software", "Music Score Maker")
    _sub(enc, "encoding-date", _dt.date.today().isoformat())
    part_list = _sub(root, "part-list")
    writers = []
    channel = 1
    for i, p in enumerate(score.parts):
        ch = 10 if p.is_percussion else channel
        if not p.is_percussion:
            channel = channel + 1 if channel + 1 != 10 else 11
            channel = min(channel, 16)
        w = _PartWriter(score, p, i, ch)
        w.score_part(part_list)
        writers.append(w)
    for i, w in enumerate(writers):
        w.write(root, first=i == 0)
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n' + DOCTYPE + "\n" + body + "\n"


def write_musicxml(score: Score, path: str | Path) -> Path:
    """Write ``.musicxml`` / ``.xml`` (plain) or ``.mxl`` (compressed)."""
    path = Path(path)
    xml = to_musicxml(score)
    if path.suffix.lower() == ".mxl":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(zipfile.ZipInfo("mimetype"), "application/vnd.recordare.musicxml")
            z.writestr("META-INF/container.xml",
                       '<?xml version="1.0" encoding="UTF-8"?>\n<container><rootfiles>'
                       '<rootfile full-path="score.musicxml" media-type="application/vnd.recordare.musicxml+xml"/>'
                       '</rootfiles></container>\n', compress_type=zipfile.ZIP_DEFLATED)
            z.writestr("score.musicxml", xml, compress_type=zipfile.ZIP_DEFLATED)
        path.write_bytes(buf.getvalue())
    else:
        path.write_text(xml, encoding="utf-8", newline="\n")
    return path
