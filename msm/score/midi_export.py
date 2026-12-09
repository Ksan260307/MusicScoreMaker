"""Standard MIDI File export of a score (sounding pitches, constant tempo)."""

from __future__ import annotations

from pathlib import Path

from ..analysis.grid import TICKS_PER_QUARTER
from ..model import DRUM_GM_NOTES
from .model import Score

MIDI_TPQ = 480


def score_to_midi(score: Score, path: str | Path, include_chord_charts: bool = False) -> Path:
    import mido

    scale = MIDI_TPQ // TICKS_PER_QUARTER
    mid = mido.MidiFile(type=1, ticks_per_beat=MIDI_TPQ, charset="utf-8")
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("track_name", name=score.title or "Music Score Maker", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(score.tempo), time=0))
    ts = score.time_signature
    meta.append(mido.MetaMessage("time_signature", numerator=ts.numerator, denominator=ts.denominator, time=0))
    now = 0
    for s in score.sections:  # rehearsal marks as markers
        if s.name:
            meta.append(mido.MetaMessage("marker", text=s.name, time=s.tick * scale - now))
            now = s.tick * scale
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)
    channel = 0
    for part in score.parts:
        if part.notation == "chords" and not include_chord_charts:
            continue
        drums = part.is_percussion
        ch = 9 if drums else channel
        if not drums:
            channel += 1
            if channel == 9:
                channel += 1
            channel = min(channel, 15)
        # a TAB staff under a staff repeats its notes: play the staff only
        tab_copy = len(part.staves) > 1 and any(st.kind == "tab" for st in part.staves)
        voices = [v for v in part.voices if not tab_copy or part.staves[v.staff - 1].kind != "tab"]
        msgs: list[tuple[int, int, mido.Message]] = []  # (abs tick, order, msg)
        for v in voices:
            for e in v.events:
                a, b = e.tick * scale, e.end * scale
                if drums:
                    notes = [DRUM_GM_NOTES[d] for d in e.drums]
                    b = a + min(b - a, MIDI_TPQ // 4)
                elif e.slash:
                    continue
                else:
                    notes = list(e.pitches)
                vel = max(1, min(127, int(e.velocity)))
                for n in notes:
                    if not 0 <= n <= 127:
                        continue
                    msgs.append((a, 1, mido.Message("note_on", channel=ch, note=n, velocity=vel)))
                    msgs.append((b, 0, mido.Message("note_off", channel=ch, note=n, velocity=0)))
        for t, syl in sorted(part.lyrics.items()):
            msgs.append((t * scale, 0.5, mido.MetaMessage("lyrics", text=syl)))  # before its note_on
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=part.name, time=0))
        if not drums:
            tr.append(mido.Message("program_change", channel=ch, program=part.instrument.gm_program, time=0))
        now = 0
        for t, _, m in sorted(msgs, key=lambda x: (x[0], x[1])):
            tr.append(m.copy(time=t - now))
            now = t
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)
    path = Path(path)
    mid.save(str(path))
    return path
