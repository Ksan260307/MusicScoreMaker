"""Independent re-reading of exported MusicXML: structural checks and note round-trip.

Used by the test-suite and the large-scale evaluation to make sure every
generated score is well-formed: measures add up in every voice, ties and
tuplets are balanced, note values match durations, and the notes read back
equal the score's events.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from ..theory import LETTER_PC

TYPE_TICKS = {"breve": 96, "whole": 48, "half": 24, "quarter": 12, "eighth": 6, "16th": 3, "32nd": 1.5}


@dataclass
class ReadNote:
    part: str
    staff: int
    voice: str
    start: int
    dur: int
    pitch: int | None  # MIDI (written), None for rests / unpitched
    rest: bool = False
    unpitched: tuple[str, int] | None = None
    instrument: str | None = None
    string_fret: tuple[int, int] | None = None
    tie_start: bool = False
    tie_stop: bool = False
    slash: bool = False


@dataclass
class ReadPart:
    id: str
    name: str
    divisions: int = 12
    measures: int = 0
    notes: list[ReadNote] = field(default_factory=list)
    harmonies: list[tuple[int, str, str, bool]] = field(default_factory=list)  # (tick, root, kind, has frame)
    staves: int = 1
    clefs: list[str] = field(default_factory=list)
    transpose_chromatic: int = 0


@dataclass
class VerifyReport:
    parts: dict[str, ReadPart]
    errors: list[str]
    bar: int

    @property
    def ok(self) -> bool:
        return not self.errors

    def events(self, part_id: str, staff: int | None = None) -> list[tuple[int, int, int]]:
        """(start, dur, pitch) of the notes of a part with ties merged (sorted)."""
        out = []
        open_: dict[tuple[str, int, int], list[int]] = {}
        for n in sorted(self.parts[part_id].notes, key=lambda n: (n.start, n.pitch or 0)):
            if n.rest or n.pitch is None or (staff is not None and n.staff != staff) or n.slash:
                continue
            k = (n.voice, n.staff, n.pitch)
            if n.tie_stop and k in open_:
                cur = open_[k]
                if cur[0] + cur[1] == n.start:
                    cur[1] += n.dur
                    if not n.tie_start:
                        out.append((cur[0], cur[1], n.pitch))
                        del open_[k]
                    continue
            if n.tie_start:
                open_[k] = [n.start, n.dur]
            else:
                out.append((n.start, n.dur, n.pitch))
        out.extend((v[0], v[1], k[2]) for k, v in open_.items())
        return sorted(out)


def _pitch(el: ET.Element) -> int:
    step = el.findtext("step")
    alter = float(el.findtext("alter") or 0)
    octave = int(el.findtext("octave"))
    return (octave + 1) * 12 + LETTER_PC[step] + int(round(alter))


def verify_musicxml(xml: str | bytes) -> VerifyReport:
    root = ET.fromstring(xml.encode("utf-8") if isinstance(xml, str) else xml)
    errors: list[str] = []
    if root.tag != "score-partwise":
        return VerifyReport({}, [f"root element is {root.tag}"], 0)
    names = {sp.get("id"): (sp.findtext("part-name") or "") for sp in root.iter("score-part")}
    parts: dict[str, ReadPart] = {}
    bar = 0
    measure_counts = set()
    for part in root.findall("part"):
        pid = part.get("id")
        if pid not in names:
            errors.append(f"part {pid} missing from part-list")
        rp = ReadPart(pid, names.get(pid, ""))
        parts[pid] = rp
        divisions = 12
        beats, beat_type = 4, 4
        m_start = 0
        measures = part.findall("measure")
        measure_counts.add(len(measures))
        rp.measures = len(measures)
        open_ties: dict[tuple[str, int, int], int] = {}
        for mi, meas in enumerate(measures):
            if meas.get("number") != str(mi + 1):
                errors.append(f"{pid}: measure {mi + 1} numbered {meas.get('number')}")
            pos = 0
            voice_len: dict[str, int] = {}
            last_start = 0
            tuplet_open: dict[str, int] = {}
            beams_open: dict[tuple[str, str], int] = {}
            for el in meas:
                if el.tag == "attributes":
                    d = el.findtext("divisions")
                    if d:
                        divisions = int(d)
                        rp.divisions = divisions
                    t = el.find("time")
                    if t is not None:
                        beats, beat_type = int(t.findtext("beats")), int(t.findtext("beat-type"))
                    st = el.findtext("staves")
                    if st:
                        rp.staves = int(st)
                    for c in el.findall("clef"):
                        rp.clefs.append((c.findtext("sign") or "") + (c.findtext("clef-octave-change") or ""))
                    tr = el.find("transpose")
                    if tr is not None:
                        rp.transpose_chromatic = int(tr.findtext("chromatic") or 0) + 12 * int(
                            tr.findtext("octave-change") or 0)
                elif el.tag == "backup":
                    pos -= int(el.findtext("duration"))
                    if pos < 0:
                        errors.append(f"{pid} m{mi + 1}: backup before the measure start")
                elif el.tag == "forward":
                    pos += int(el.findtext("duration"))
                elif el.tag == "harmony":
                    off = int(el.findtext("offset") or 0)
                    root_step = el.findtext("root/root-step") or ""
                    rp.harmonies.append((m_start + pos + off, root_step, el.findtext("kind") or "",
                                         el.find("frame") is not None))
                elif el.tag == "note":
                    dur = int(el.findtext("duration") or 0)
                    is_chord = el.find("chord") is not None
                    start = last_start if is_chord else pos
                    voice = el.findtext("voice") or "1"
                    staff = int(el.findtext("staff") or 1)
                    rest = el.find("rest") is not None
                    pitch = None
                    up = None
                    if el.find("pitch") is not None:
                        pitch = _pitch(el.find("pitch"))
                    elif el.find("unpitched") is not None:
                        u = el.find("unpitched")
                        up = (u.findtext("display-step"), int(u.findtext("display-octave")))
                    ties = [t.get("type") for t in el.findall("tie")]
                    tech = el.find("notations/technical")
                    sf = None
                    if tech is not None and tech.find("string") is not None:
                        sf = (int(tech.findtext("string")), int(tech.findtext("fret")))
                    inst = el.find("instrument")
                    n = ReadNote(pid, staff, voice, m_start + start, dur, pitch, rest, up,
                                 inst.get("id") if inst is not None else None, sf,
                                 "start" in ties, "stop" in ties, el.findtext("notehead") == "slash")
                    rp.notes.append(n)
                    # note value vs duration
                    typ = el.findtext("type")
                    measure_rest = rest and el.find("rest").get("measure") == "yes"
                    if typ is None and not measure_rest:
                        errors.append(f"{pid} m{mi + 1}: note without type")
                    elif typ is not None and not measure_rest:
                        val = TYPE_TICKS[typ] * divisions / 12
                        dots = len(el.findall("dot"))
                        val *= {0: 1, 1: 1.5, 2: 1.75}[dots]
                        tm = el.find("time-modification")
                        if tm is not None:
                            val = val * int(tm.findtext("normal-notes")) / int(tm.findtext("actual-notes"))
                        if abs(val - dur) > 1e-6:
                            errors.append(f"{pid} m{mi + 1}: {typ}{'.' * dots} does not match duration {dur}")
                    # ties
                    if pitch is not None and not rest:
                        k = (voice, staff, pitch)
                        if "stop" in ties:
                            if open_ties.get(k) != m_start + start:
                                errors.append(f"{pid} m{mi + 1}: tie stop without a matching start ({pitch})")
                            open_ties.pop(k, None)
                        if "start" in ties:
                            open_ties[k] = m_start + start + dur
                    for tp in el.findall("notations/tuplet"):
                        if tp.get("type") == "start":
                            tuplet_open[voice] = tuplet_open.get(voice, 0) + 1
                        else:
                            tuplet_open[voice] = tuplet_open.get(voice, 0) - 1
                    for b in el.findall("beam"):
                        k2 = (voice, b.get("number"))
                        if b.text == "begin":
                            beams_open[k2] = beams_open.get(k2, 0) + 1
                        elif b.text == "end":
                            beams_open[k2] = beams_open.get(k2, 0) - 1
                    if not is_chord:
                        last_start = pos
                        pos += dur
                        voice_len[voice] = voice_len.get(voice, 0) + dur
            bar = int(round(beats * 4 / beat_type * divisions))
            for v, length in voice_len.items():
                if length != bar:
                    errors.append(f"{pid} m{mi + 1}: voice {v} lasts {length} (bar {bar})")
            if any(tuplet_open.values()):
                errors.append(f"{pid} m{mi + 1}: unbalanced tuplet")
            if any(beams_open.values()):
                errors.append(f"{pid} m{mi + 1}: unbalanced beams")
            m_start += bar
        if open_ties:
            errors.append(f"{pid}: {len(open_ties)} ties never closed")
    if len(measure_counts) > 1:
        errors.append(f"parts have different measure counts: {sorted(measure_counts)}")
    return VerifyReport(parts, errors, bar)
