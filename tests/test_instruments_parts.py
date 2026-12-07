"""Instrument catalog, range helpers, part configuration and analysis-based part suggestions."""

from __future__ import annotations

import json

import pytest

from msm.analysis.parts import PartConfig, PartSuggestion, default_parts, suggest_parts
from msm.analysis.pipeline import compute_stats
from msm.instruments import (INSTRUMENTS, NOTATION_LABELS, best_octave_shift, get_instrument,
                             instruments_for_family, range_fit)
from msm.model import DrumHit, NoteEvent, SourceTrack

CLEFS = {"treble", "bass", "grand", "treble_8vb", "bass_8vb", "percussion", "alto"}
FAMILIES = {"keyboard", "guitar", "bass", "ukulele", "voice", "strings", "wind", "brass", "drums"}


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("iid", list(INSTRUMENTS))
class TestCatalog:
    def test_basic_fields(self, iid):
        inst = INSTRUMENTS[iid]
        assert inst.id == iid and inst.name
        assert inst.family in FAMILIES and inst.clef in CLEFS
        assert 0 <= inst.range[0] < inst.range[1] <= 127
        assert inst.default_notation in inst.notations
        assert set(inst.notations) <= set(NOTATION_LABELS)
        assert 0 <= inst.gm_program <= 127 and inst.max_polyphony >= 1

    def test_fretted_consistency(self, iid):
        inst = INSTRUMENTS[iid]
        if inst.is_fretted:
            assert inst.frets > 0
            ids = [t.id for t in inst.tunings]
            assert len(ids) == len(set(ids)) and ids[0] == "standard"
            n = len(inst.tunings[0].strings)
            assert all(len(t.strings) == n for t in inst.tunings)
            assert inst.max_polyphony >= min(n, 2)
            assert "tab" in inst.notations or "staff_tab" in inst.notations
        else:
            assert inst.frets == 0 and inst.tuning() is None
            assert "tab" not in inst.notations

    def test_transposition_labels(self, iid):
        inst = INSTRUMENTS[iid]
        assert bool(inst.transposition_name) == (inst.written_offset % 12 != 0)

    def test_json_serialisable(self, iid):
        d = json.loads(json.dumps(INSTRUMENTS[iid].to_dict(), ensure_ascii=False))
        assert d["id"] == iid and d["notations"]


class TestTunings:
    @pytest.mark.parametrize("iid,n", [("guitar", 6), ("bass", 4), ("bass5", 5), ("ukulele", 4),
                                       ("baritone_ukulele", 4)])
    def test_string_counts(self, iid, n):
        assert len(get_instrument(iid).tuning().strings) == n

    def test_standard_guitar(self):
        t = get_instrument("guitar").tuning()
        assert t.strings == (40, 45, 50, 55, 59, 64) and t.label() == "E A D G B E"

    def test_ukulele_reentrant(self):
        hi, lo = get_instrument("ukulele").tuning("standard"), get_instrument("ukulele").tuning("low_g")
        assert hi.strings[0] == 67 and lo.strings[0] == 55 and hi.strings[1:] == lo.strings[1:]

    @pytest.mark.parametrize("tid,low", [("drop_d", 38), ("half_down", 39), ("whole_down", 38), ("open_e", 40)])
    def test_alternate_guitar_tunings(self, tid, low):
        assert get_instrument("guitar").tuning(tid).strings[0] == low

    def test_bass_tunings(self):
        assert get_instrument("bass").tuning().strings == (28, 33, 38, 43)
        assert get_instrument("bass5").tuning().strings[0] == 23

    def test_unknown_tuning(self):
        with pytest.raises(KeyError):
            get_instrument("guitar").tuning("nashville_12")

    def test_playable_range(self):
        g = get_instrument("guitar")
        assert g.playable_range() == (40, 64 + 22)
        assert g.playable_range("drop_d") == (38, 86)
        assert g.playable_range(capo=2) == (42, 86)
        assert get_instrument("ukulele").playable_range() == (60, 69 + 15)
        assert get_instrument("flute").playable_range() == get_instrument("flute").range

    def test_tuning_dict(self):
        d = get_instrument("bass").tuning().to_dict()
        assert d["label"] == "E A D G" and d["strings"] == [28, 33, 38, 43]


class TestLookup:
    def test_get_unknown(self):
        with pytest.raises(KeyError, match="available"):
            get_instrument("theremin")

    def test_families(self):
        assert {i.id for i in instruments_for_family("bass")} == {"bass", "bass5"}
        assert {i.id for i in instruments_for_family("ukulele")} == {"ukulele", "baritone_ukulele"}
        assert {i.id for i in instruments_for_family("wind", "brass")} == {"flute", "clarinet", "alto_sax",
                                                                            "tenor_sax", "trumpet"}

    def test_required_instruments_present(self):
        # the app promises staff + guitar / ukulele / bass TAB at least
        for iid in ("piano", "voice", "guitar", "ukulele", "bass", "drums"):
            assert iid in INSTRUMENTS
        assert "tab" in get_instrument("guitar").notations
        assert "tab" in get_instrument("ukulele").notations
        assert "tab" in get_instrument("bass").notations

    @pytest.mark.parametrize("iid,offset", [("guitar", 12), ("bass", 12), ("clarinet", 2), ("alto_sax", 9),
                                            ("tenor_sax", 14), ("trumpet", 2), ("piano", 0), ("flute", 0)])
    def test_written_offsets(self, iid, offset):
        assert get_instrument(iid).written_offset == offset


# ---------------------------------------------------------------------------
# range helpers
# ---------------------------------------------------------------------------

class TestRangeHelpers:
    def test_range_fit(self):
        assert range_fit([60, 62, 90], 55, 80) == pytest.approx(2 / 3)
        assert range_fit([], 0, 1) == 1.0
        assert range_fit([55, 80], 55, 80) == 1.0

    def test_shift_up_when_too_low(self):
        shift, fit = best_octave_shift([36, 40, 43], 48, 84)
        assert shift == 12 and fit == 1.0

    def test_shift_down_when_too_high(self):
        assert best_octave_shift([90, 95, 100], 48, 84) == (-24, 1.0)
        assert best_octave_shift([86, 90], 48, 84) == (-12, 1.0)

    def test_no_shift_when_fits(self):
        assert best_octave_shift([60, 64, 67], 48, 84) == (0, 1.0)

    def test_smallest_shift_preferred(self):
        # both +12 and +24 fit: the smaller one wins
        assert best_octave_shift([30, 31], 40, 90)[0] == 12

    def test_up_preferred_on_tie(self):
        # range of exactly one octave: +12 and -12 give the same fit
        shift, fit = best_octave_shift([60, 72], 66, 78)
        assert fit == 0.5 and shift == 0
        shift, fit = best_octave_shift([54, 78], 60, 72)
        assert fit == 0.5 and shift == 12  # +12 and -12 tie: shifting up wins

    def test_max_octaves(self):
        assert best_octave_shift([10], 60, 70, max_octaves=2)[1] == 0.0
        assert best_octave_shift([10], 60, 70, max_octaves=5) == (60, 1.0)

    def test_empty(self):
        assert best_octave_shift([], 0, 10) == (0, 1.0)


# ---------------------------------------------------------------------------
# PartConfig
# ---------------------------------------------------------------------------

def part(**kw) -> PartConfig:
    base = dict(id="p1", source="melody", instrument="voice", notation="staff")
    base.update(kw)
    return PartConfig(**base)


TRACKS = {"melody": "melody", "bass": "bass", "other": "harmony", "drums": "drums"}


class TestPartConfig:
    @pytest.mark.parametrize("kw", [
        dict(),
        dict(instrument="guitar", notation="tab", tuning="drop_d", capo=3),
        dict(instrument="guitar", notation="staff_tab"),
        dict(source="bass", instrument="bass5", notation="staff_tab", octave_shift=-12),
        dict(source="other", instrument="piano", notation="grand", difficulty=1),
        dict(source="drums", instrument="drums", notation="percussion"),
        dict(source="chords", instrument="ukulele", notation="chords"),
        dict(transpose=-5, difficulty=5),
        dict(instrument="ukulele", notation="tab", tuning="low_g"),
    ])
    def test_valid(self, kw):
        part(**kw).validate(TRACKS)

    @pytest.mark.parametrize("kw,msg", [
        (dict(instrument="theremin"), "未対応の楽器"),
        (dict(instrument="voice", notation="tab"), "記譜法"),
        (dict(instrument="guitar", notation="tab", tuning="nashville"), "チューニング"),
        (dict(instrument="flute", tuning="standard"), "チューニング"),
        (dict(instrument="guitar", notation="tab", capo=13), "カポ"),
        (dict(instrument="guitar", notation="tab", capo=-1), "カポ"),
        (dict(capo=2), "フレット楽器"),
        (dict(octave_shift=7), "octave_shift"),
        (dict(octave_shift=48), "octave_shift"),
        (dict(transpose=30), "移調"),
        (dict(difficulty=0), "難易度"),
        (dict(difficulty=6), "難易度"),
        (dict(source="vocals"), "存在しない"),
        (dict(source="chords"), "コード譜"),
        (dict(instrument="guitar", notation="chords"), "コード譜"),
        (dict(source="drums", instrument="piano", notation="grand"), "ドラム"),
        (dict(source="bass", instrument="drums", notation="percussion"), "ドラム"),
    ])
    def test_invalid(self, kw, msg):
        with pytest.raises(ValueError, match=msg):
            part(**kw).validate(TRACKS)

    def test_name_set_validation_skips_kind_checks(self):
        part(source="drums", instrument="voice").validate(set(TRACKS))

    def test_without_tracks(self):
        part(source="anything").validate()

    def test_round_trip(self):
        p = part(instrument="guitar", notation="tab", tuning="dadgad", capo=2, transpose=3, difficulty=2)
        assert PartConfig.from_dict(p.to_dict()) == p

    def test_from_dict_ignores_unknown_keys(self):
        p = PartConfig.from_dict({**part().to_dict(), "colour": "red", "notation_label": "五線譜"})
        assert p == part()

    def test_defaults(self):
        p = part()
        assert p.difficulty == 3 and p.enabled and p.capo == 0 and p.transpose == 0 and p.octave_shift == 0


# ---------------------------------------------------------------------------
# suggestions
# ---------------------------------------------------------------------------

def track(name, kind, pitches, poly=1, derived=False, label="") -> SourceTrack:
    notes = []
    for i, p in enumerate(pitches):
        for k in range(poly):
            notes.append(NoteEvent(i * 0.5, i * 0.5 + 0.45, p + 4 * k, 90))
    t = SourceTrack(name, kind, notes=notes, derived=derived, label=label or name)
    t.stats = compute_stats(notes, len(pitches) * 0.5 + 1)
    return t


def drum_track() -> SourceTrack:
    hits = [DrumHit(i * 0.25, "hihat", 80) for i in range(32)]
    return SourceTrack("drums", "drums", drum_hits=hits, label="ドラム")


@pytest.fixture
def band():
    return [track("vocals", "melody", [60, 62, 64, 65, 67, 69], label="ボーカル"),
            track("bass", "bass", [36, 43, 41, 38]),
            track("other", "harmony", [52, 55, 57, 53], poly=3, label="その他（伴奏）"),
            drum_track()]


def recommended(sugs):
    return [(s.part.source, s.part.instrument, s.part.notation) for s in sugs if s.recommended]


class TestSuggestions:
    def test_full_band(self, band):
        sugs = suggest_parts(band)
        assert recommended(sugs) == [("vocals", "voice", "staff"), ("bass", "bass", "staff_tab"),
                                     ("other", "piano", "grand"), ("drums", "drums", "percussion"),
                                     ("chords", "guitar", "chords")]

    def test_every_suggestion_is_valid(self, band):
        kinds = {t.name: t.kind for t in band}
        for s in suggest_parts(band):
            s.part.validate(kinds)

    def test_ids_unique(self, band):
        ids = [s.part.id for s in suggest_parts(band)]
        assert len(ids) == len(set(ids))

    def test_enabled_matches_recommended(self, band):
        assert all(s.part.enabled == s.recommended for s in suggest_parts(band))

    def test_offers_tab_for_guitar_ukulele_bass(self, band):
        offers = {(s.part.instrument, s.part.notation) for s in suggest_parts(band)}
        assert ("guitar", "staff_tab") in offers and ("ukulele", "tab") in offers and ("bass", "tab") in offers

    def test_low_b_bass_suggests_five_string(self):
        sugs = suggest_parts([track("bass", "bass", [23, 28, 35, 30])], has_chords=False)
        main = [s for s in sugs if s.recommended][0]
        assert main.part.instrument == "bass5" and "5弦" in main.reason and main.in_range_ratio == 1.0

    def test_low_melody_shifted_for_voice(self):
        sugs = suggest_parts([track("lead", "melody", [40, 43, 45, 47])], has_chords=False)
        voice = [s for s in sugs if s.part.instrument == "voice"][0]
        assert voice.part.octave_shift == 12 and voice.in_range_ratio == 1.0

    def test_flute_range_handled(self):
        sugs = suggest_parts([track("lead", "melody", [48, 50, 52])], has_chords=False)
        flute = [s for s in sugs if s.part.instrument == "flute"][0]
        assert flute.part.octave_shift == 12

    def test_single_line_harmony_prefers_guitar(self):
        sugs = suggest_parts([track("guitar", "harmony", [52, 55, 57, 59])], has_chords=False)
        assert recommended(sugs) == [("guitar", "guitar", "staff_tab")]

    def test_second_tracks_not_recommended(self):
        tracks = [track("vocals", "melody", [60, 62]), track("lead2", "melody", [72, 74]),
                  track("bass", "bass", [40, 43]), track("bass2", "bass", [36, 38])]
        rec = recommended(suggest_parts(tracks, has_chords=False))
        assert [r[0] for r in rec] == ["vocals", "bass"]

    def test_derived_melody_title(self):
        sugs = suggest_parts([track("melody_line", "melody", [60, 62], derived=True, label="伴奏の最上声")],
                             has_chords=False)
        assert sugs[0].part.name == "メロディ"

    def test_named_melody_title(self):
        sugs = suggest_parts([track("guitar_lead", "melody", [60, 62], label="ギター")], has_chords=False)
        assert sugs[0].part.name == "メロディ（ギター）"

    def test_no_chords(self, band):
        assert not [s for s in suggest_parts(band, has_chords=False) if s.part.source == "chords"]

    def test_empty(self):
        assert suggest_parts([], has_chords=False) == []
        assert recommended(suggest_parts([], has_chords=True)) == [("chords", "guitar", "chords")]

    def test_chord_chart_not_recommended_for_a_single_line(self):
        """Chords guessed from an unaccompanied solo are unreliable (GuitarSet solos): offered, not recommended."""
        solo = [track("mix", "harmony", [64, 67, 69, 71, 72, 74]), track("bass_line", "bass", [40, 43], derived=True),
                track("melody", "melody", [64, 67, 69], derived=True)]
        sugs = suggest_parts(solo, has_chords=True)
        chart = [s for s in sugs if s.part.source == "chords"]
        assert chart and not any(s.recommended for s in chart) and "参考" in chart[0].reason
        assert ("chords", "guitar", "chords") not in recommended(sugs)

    @pytest.mark.parametrize("tracks", [
        [("other", "harmony", [52, 55, 57, 53], 3, False)],  # chordal accompaniment
        [("vocals", "melody", [60, 62, 64], 1, False), ("bass", "bass", [36, 43, 41], 1, False)],  # real bass line
    ])
    def test_chord_chart_recommended_with_accompaniment(self, tracks):
        ts = [track(n, k, p, poly=poly, derived=d) for n, k, p, poly, d in tracks]
        assert ("chords", "guitar", "chords") in recommended(suggest_parts(ts, has_chords=True))

    def test_default_parts(self, band):
        parts = default_parts(band)
        assert [p.instrument for p in parts] == ["voice", "bass", "piano", "drums", "guitar"]
        assert all(isinstance(p, PartConfig) and p.enabled for p in parts)

    def test_suggestion_dict(self, band):
        d = suggest_parts(band)[0].to_dict()
        assert d["notation_label"] == "五線譜" and d["instrument_name"] == "ボーカル（メロディ）"
        assert {"id", "source", "instrument", "notation", "reason", "in_range_ratio", "recommended"} <= set(d)
        json.dumps(d, ensure_ascii=False)

    def test_fretted_suggestions_have_tuning(self, band):
        for s in suggest_parts(band):
            inst = get_instrument(s.part.instrument)
            assert (s.part.tuning is not None) == inst.is_fretted

    def test_suggestion_type(self, band):
        assert all(isinstance(s, PartSuggestion) for s in suggest_parts(band))

    def test_stats_missing_still_works(self):
        t = SourceTrack("bass", "bass", notes=[NoteEvent(0, 1, 24)])
        sugs = suggest_parts([t], has_chords=False)
        assert sugs[0].part.instrument == "bass5"
