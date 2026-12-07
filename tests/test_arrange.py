"""Arrangement with Claude: bar text, analysis summary, arrangement checks, the repair loop and the CLI.

No test here calls the Claude API: a fake generator (or a fake SDK client) returns canned replies.
The one live test is marked ``network`` and runs only with MSM_CLAUDE_LIVE=1 (it is billed).
"""

from __future__ import annotations

import copy
import json
import os
from fractions import Fraction
from types import SimpleNamespace

import pytest

import msm.arrange.claude as claude_mod
from msm.analysis.parts import PartConfig
from msm.arrange import (ARRANGEMENT_SCHEMA, SYSTEM_PROMPT, AnthropicGenerator, ArrangeError, ArrangeOptions,
                         ArrangeRequest, Arrangement, Generation, arrange, arrangement_result, build_user_message,
                         compile_arrangement, summarize_analysis)
from msm.arrange.arrangement import NOTATIONS, ROLES, TIME_SIGNATURES
from msm.arrange.claude import NO_CREDENTIALS
from msm.arrange.prompt import DIFFICULTY_GUIDE
from msm.arrange.text import (fmt_bar_ranges, fmt_chords, fmt_drums, fmt_pitched, fmt_quarters, parse_bar_spec,
                              parse_chords, parse_drums, parse_pitched, parse_quarters, quarters_to_ticks)
from msm.cli import main
from msm.instruments import INSTRUMENTS
from msm.model import QChord, QDrumHit, QNote
from msm.score import ScoreOptions, build_score, to_musicxml
from msm.score.verify import verify_musicxml
from msm.theory import Chord, Key, TimeSignature

from .score_util import basic_drums, block_harmony, make_result, scale_melody

CHART = [(a + 192 * k, 48, s) for k in range(2) for a, s in ((0, "C"), (48, "Am"), (96, "F"), (144, "G7"))]


def song(**kw):
    """8 bars of 4/4 in C at 120: melody, accompaniment, drums and a I-vi-IV-V chart."""
    return make_result({"vocals": ("melody", scale_melody(60, 16, 24)), "other": ("harmony", block_harmony(CHART)),
                        "drums": ("drums", basic_drums(8))}, CHART, **kw)


def piano_arrangement(**over) -> dict:
    d = {"title": "ピアノソロ", "summary": "右手でメロディ、左手で和音を弾きます。", "key": "C", "time_signature": "4/4",
         "tempo": 120, "measures": 8,
         "chords": [{"bars": "1-8", "chords": "0:C 2:G"}],
         "parts": [{"name": "ピアノ", "instrument": "piano", "notation": "grand", "role": "melody", "capo": 0,
                    "bars": [{"bars": "1-8", "notes": "0:E5:1 1:D5:0.5 1.5:C5:0.5 2:D5:2",
                              "lower": "0:C3+G3:2 2:G2+D3:2"}]}]}
    d.update(over)
    return d


def band_arrangement() -> dict:
    return {
        "title": "バンド編成", "summary": "ギター・ベース・ドラム・フルート。", "key": "C", "time_signature": "4/4",
        "tempo": 100, "measures": 4,
        "chords": [{"bars": "1", "chords": "0:C"}, {"bars": "2", "chords": "0:Am"}, {"bars": "3", "chords": "0:F 2:G7"},
                   {"bars": "4", "chords": "0:C"}],
        "parts": [
            {"name": "フルート", "instrument": "flute", "notation": "staff", "role": "melody", "capo": 0,
             "bars": [{"bars": "1-4", "notes": "0:G5:1 1:E5:1 2:C5:2", "lower": ""}]},
            {"name": "ギター", "instrument": "guitar", "notation": "staff_tab", "role": "harmony", "capo": 2,
             "bars": [{"bars": "1-4", "notes": "0:E3+G3+C4:2 2:E3+G3+C4:2", "lower": ""}]},
            {"name": "ベース", "instrument": "bass", "notation": "staff_tab", "role": "bass", "capo": 0,
             "bars": [{"bars": "1-4", "notes": "0:C2:1 1:G2:1 2:C2:2", "lower": ""}]},
            {"name": "ドラム", "instrument": "drums", "notation": "percussion", "role": "drums", "capo": 0,
             "bars": [{"bars": "1-4", "notes": "0:kick+hihat 0.5:hihat 1:snare+hihat 1.5:hihat 2:kick+hihat "
                                               "2.5:hihat 3:snare+hihat 3.5:hihat", "lower": ""},
                      {"bars": "4", "notes": "0:kick+crash 1:snare 2:tom_high 2.5:tom_mid 3:tom_low 3.5:snare",
                       "lower": ""}]},
            {"name": "コード譜", "instrument": "guitar", "notation": "chords", "role": "harmony", "capo": 0, "bars": []},
        ]}


def compiled_score(d: dict, difficulty: int = 3, **opts):
    arr = Arrangement.from_dict(d)
    comp = compile_arrangement(arr, difficulty=difficulty)
    res, parts = arrangement_result(arr, comp, {"title": "テスト"})
    return comp, res, parts, build_score(res, parts, ScoreOptions(**opts))


# ============================================================================= bar text
@pytest.mark.parametrize("text,value", [("0", 0), ("1", 1), ("0.5", Fraction(1, 2)), ("1.25", Fraction(5, 4)),
                                        ("1/3", Fraction(1, 3)), ("4/3", Fraction(4, 3)), ("1+1/3", Fraction(4, 3)),
                                        (".5", Fraction(1, 2)), ("2/6", Fraction(1, 3)), (" 3 ", 3)])
def test_parse_quarters(text, value):
    assert parse_quarters(text) == value


@pytest.mark.parametrize("bad", ["", "a", "1/0", "-1", "1.5/2", "1//3", "1+", "+1/3", "1e3"])
def test_parse_quarters_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_quarters(bad)


@pytest.mark.parametrize("ticks", range(0, 73))
def test_fmt_quarters_round_trips_every_tick(ticks):
    text = fmt_quarters(ticks)
    assert quarters_to_ticks(parse_quarters(text)) == (ticks, True)


def test_fmt_quarters_prefers_decimals_and_thirds():
    assert [fmt_quarters(t) for t in (0, 12, 6, 3, 21, 4, 8, 16, 2)] == ["0", "1", "0.5", "0.25", "1.75", "1/3",
                                                                        "2/3", "4/3", "1/6"]


@pytest.mark.parametrize("text,ticks,on_grid", [("0.333", 4, True), ("0.33", 4, True), ("0.3", 4, False),
                                                ("0.667", 8, True), ("0.1", 1, False)])
def test_quarters_snap_to_the_tick_grid(text, ticks, on_grid):
    assert quarters_to_ticks(parse_quarters(text)) == (ticks, on_grid)


@pytest.mark.parametrize("spec,bars", [("3", [3]), ("1-4", [1, 2, 3, 4]), ("1-2,5", [1, 2, 5]),
                                       ("1,3,5", [1, 3, 5]), (" 2 - 3 ", [2, 3]), (7, [7]), ("4-4", [4]),
                                       ("1-2,2-3", [1, 2, 3]), ("1〜2", [1, 2])])
def test_parse_bar_spec(spec, bars):
    assert parse_bar_spec(spec, 8) == bars


@pytest.mark.parametrize("spec", ["", "0", "9", "5-3", "1-9", "x", "1-", "1;2"])
def test_parse_bar_spec_rejects(spec):
    with pytest.raises(ValueError):
        parse_bar_spec(spec, 8)


def test_fmt_bar_ranges():
    assert fmt_bar_ranges([1, 2, 3, 5, 7, 8]) == "1-3,5,7-8"
    assert fmt_bar_ranges([4]) == "4"
    assert parse_bar_spec(fmt_bar_ranges([1, 2, 3, 5, 7, 8]), 8) == [1, 2, 3, 5, 7, 8]


def test_parse_pitched_notes_chords_and_ties():
    p = parse_pitched("0:C4:1 1:E4+G4:0.5 1.5:Bb3:0.5 2:C#5:1/3 3:D4:3", 48)
    assert not p.errors and not p.issues
    assert p.notes == [(0, 12, 60), (12, 6, 64), (12, 6, 67), (18, 6, 58), (24, 4, 73), (36, 36, 62)]


def test_parse_pitched_same_start_different_lengths():
    p = parse_pitched("0:C3:4 0:E4:1 1:G4:1", 48)
    assert p.notes == [(0, 48, 48), (0, 12, 64), (12, 12, 67)]


@pytest.mark.parametrize("token,fragment", [("0:C4", "形式"), ("4:C4:1", "小節の外"), ("0:H4:1", "音名"),
                                            ("0:C4:0", "0 より大きく"), ("x:C4:1", "開始位置"), ("0:C4:y", "長さ"),
                                            ("0::1", "音高"), ("0:C11:1", "範囲外")])
def test_parse_pitched_errors(token, fragment):
    p = parse_pitched(token, 48)
    assert not p.notes and len(p.errors) == 1 and fragment in p.errors[0]


def test_parse_pitched_snaps_off_grid_positions():
    p = parse_pitched("0.3:C4:0.7", 48)
    assert p.notes == [(4, 8, 60)] and len(p.issues) == 2 and not p.errors


def test_parse_pitched_skips_only_the_bad_token():
    p = parse_pitched("0:C4:1 1:Q4:1 2:E4:1", 48)
    assert [n[2] for n in p.notes] == [60, 64] and len(p.errors) == 1


def test_parse_drums_with_aliases():
    p = parse_drums("0:bd+hh 0.5:HH 1:sd+oh 2:Floor-Tom 3:cymbal+ride", 48)
    assert not p.errors
    assert p.hits == [(0, "kick"), (0, "hihat"), (6, "hihat"), (12, "snare"), (12, "hihat_open"), (24, "tom_low"),
                      (36, "crash"), (36, "ride")]


def test_parse_drums_errors():
    p = parse_drums("0:kick+cowbell 1:snare:1 5:kick", 48)
    assert p.hits == [(0, "kick")] and len(p.errors) == 3


def test_parse_chords():
    p = parse_chords("0:C 1:G7/B 2:Dm7b5 3:N.C.", 48)
    assert not p.errors
    assert p.chords == [(0, Chord(0)), (12, Chord(7, "7", 11)), (24, Chord(2, "hdim7")), (36, None)]
    bad = parse_chords("0:Cxyz C", 48)
    assert not bad.chords and len(bad.errors) == 2


def test_fmt_pitched_groups_chords_and_spells_for_the_key():
    notes = [QNote(48, 12, 60), QNote(48, 12, 64), QNote(48, 24, 48), QNote(60, 6, 70)]
    assert fmt_pitched(notes, 48) == "0:C4+E4:1 0:C3:2 1:A#4:0.5"
    assert fmt_pitched(notes, 48, Key.parse("F")) == "0:C4+E4:1 0:C3:2 1:Bb4:0.5"


def test_fmt_drums_orders_instruments():
    hits = [QDrumHit(0, "hihat"), QDrumHit(0, "kick"), QDrumHit(6, "hihat"), QDrumHit(0, "hihat")]
    assert fmt_drums(hits, 0) == "0:kick+hihat 0.5:hihat"


def test_fmt_chords_repeats_held_chords_at_the_bar_start():
    chart = [QChord(0, 72, Chord(0)), QChord(72, 24, Chord(7, "7")), QChord(96, 48, None)]
    assert fmt_chords(chart, 0, 48) == "0:C"
    assert fmt_chords(chart, 48, 48) == "0:C 2:G7"
    assert fmt_chords(chart, 96, 48) == "0:N.C."


# ============================================================================= analysis summary
def test_summary_lists_song_facts_chords_and_tracks():
    text = summarize_analysis(song())
    for fragment in ("C major", "ハ長調", "拍子: 4/4", "四分音符 = 120", "小節数: 8", "## コード進行",
                     "1: 0:C", "4: 0:G7", "## メロディ", "## 伴奏", "## ドラム", "track: vocals"):
        assert fragment in text, fragment


def test_summary_folds_repeated_bars():
    text = summarize_analysis(song())
    assert "2-4: 0:kick+hihat 0.5:hihat" in text and "6-8: 0:kick+hihat" in text


def test_summary_bar_text_parses_back_to_the_notes():
    res = song()
    text = summarize_analysis(res)
    section = text.split("## メロディ", 1)[1].split("##", 1)[0]
    rows = [r for r in section.splitlines()[1:] if r.strip()]
    notes = []
    for row in rows:
        bars, body = row.split(": ", 1)
        for b in parse_bar_spec(bars, 8):
            notes += [((b - 1) * 48 + t, d, p) for t, d, p in parse_pitched(body, 48).notes]
    assert sorted(notes) == sorted((n.tick, n.dur, n.pitch) for n in res.track("vocals").q_notes)


def test_summary_excerpt_and_budget():
    res = song()
    text = summarize_analysis(res, max_measures=4)
    assert "全 8 小節のうち最初の 4 小節" in text and "\n5: " not in text
    short = summarize_analysis(res, budget=300)
    assert "省略" in short and len(short) < len(text)


def test_summary_never_contains_local_paths():
    res = song()
    res.source = {"type": "file", "name": "my song.wav", "path": "C:/Users/someone/Music/my song.wav"}
    text = summarize_analysis(res)
    assert "曲名: my song" in text and "Users" not in text and "C:/" not in text


def test_summary_without_chords():
    res = make_result({"vocals": ("melody", scale_melody(60, 8, 12))}, [])
    assert "コードは検出されませんでした" in summarize_analysis(res)


def test_user_message_carries_the_request():
    req = ArrangeRequest(instruction="しっとりと", instruments=["piano", "flute"], difficulty=2, style="ボサノバ",
                         max_measures=4)
    text = build_user_message(song(), req)
    for fragment in ("# 編曲の依頼", "ピアノ（piano）", "フルート（flute）", "難易度: 2（初級）", "スタイル: ボサノバ",
                     "最初の 4 小節", "要望: しっとりと"):
        assert fragment in text, fragment
    assert "おまかせ" in build_user_message(song(), ArrangeRequest())


def test_system_prompt_documents_every_instrument_and_level():
    for inst in INSTRUMENTS:
        assert f"| {inst} |" in SYSTEM_PROMPT
    for k, (label, _) in DIFFICULTY_GUIDE.items():
        assert f"難易度 {k}（{label}）" in SYSTEM_PROMPT
    assert "C4 = 中央のド" in SYSTEM_PROMPT and "lower" in SYSTEM_PROMPT


# ============================================================================= schema
def _walk(schema: dict, path: str = "$"):
    yield path, schema
    for name, sub in schema.get("properties", {}).items():
        yield from _walk(sub, f"{path}.{name}")
    if "items" in schema:
        yield from _walk(schema["items"], f"{path}[]")


def test_schema_follows_structured_output_rules():
    banned = {"minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems", "pattern", "$ref", "oneOf",
              "anyOf", "allOf", "uniqueItems"}
    for path, node in _walk(ARRANGEMENT_SCHEMA):
        assert not banned & set(node), path
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False, path
            assert set(node["required"]) == set(node["properties"]), path


def test_schema_enums_match_the_tables():
    part = ARRANGEMENT_SCHEMA["properties"]["parts"]["items"]["properties"]
    assert part["instrument"]["enum"] == list(INSTRUMENTS)
    assert set(part["notation"]["enum"]) == set(NOTATIONS)
    assert part["role"]["enum"] == list(ROLES)
    for ts in ARRANGEMENT_SCHEMA["properties"]["time_signature"]["enum"]:
        TimeSignature.parse(ts)
    assert "4/4" in TIME_SIGNATURES


# ============================================================================= compile & render
def test_band_arrangement_compiles_without_problems():
    comp, res, parts, score = compiled_score(band_arrangement())
    assert comp.problems == []
    assert [p.notation for p in parts] == ["staff", "staff_tab", "staff_tab", "percussion", "chords"]
    assert all(p.as_written for p in parts)
    assert score.measure_count == 4 and abs(score.tempo - 100) < 0.01
    assert [c.label() for c in res.chord_chart] == ["C", "Am", "F", "G7", "C"]
    rep = verify_musicxml(to_musicxml(score))
    assert rep.errors == []


def test_drum_pattern_and_fill_are_kept():
    _, _, _, score = compiled_score(band_arrangement(), difficulty=1)
    drums = next(p for p in score.parts if p.notation == "percussion")
    hands = [e for v in drums.voices if v.staff == 1 for e in v.events if v.number == 1]
    bar4 = sorted({d for e in hands if e.tick >= 144 for d in e.drums})
    assert bar4 == ["crash", "snare", "tom_high", "tom_low", "tom_mid"]
    assert drums.stats["hits"] == 3 * 12 + 7  # level 1 would reduce a fill to a basic beat


def test_capo_reaches_the_tab_part():
    _, _, parts, score = compiled_score(band_arrangement())
    guitar = next(p for p in score.parts if p.name == "ギター")
    assert guitar.capo == 2 and parts[1].capo == 2
    assert all(f >= 0 for e in guitar.voices[1].events for _, f in e.frets)


def test_arrangement_is_rendered_as_written_at_every_level():
    d = piano_arrangement()
    d["parts"][0]["bars"][0]["notes"] = "0:C5:0.25 0.25:D5:0.25 0.5:E5:0.25 0.75:F5:0.25 1:G5:1/3 4/3:A5:1/3 " \
                                        "5/3:B5:1/3 2:C6:2"
    for level in (1, 3, 5):
        _, _, _, score = compiled_score(d, difficulty=level)
        rh = score.parts[0].voices[0].events
        assert [e.dur for e in rh[:8]] == [3, 3, 3, 3, 4, 4, 4, 24], level
        assert score.parts[0].stats["difficulty"] == level


def test_grand_staff_hands_are_kept_apart():
    d = piano_arrangement()
    d["parts"][0]["bars"][0] = {"bars": "1-8", "notes": "0:A3:4", "lower": "0:E4:2 2:C3:2"}  # crossing hands
    _, _, parts, score = compiled_score(d)
    assert parts[0].lower_source == "arr1_lh"
    rh, lh = score.parts[0].voices
    assert (rh.staff, lh.staff) == (1, 2)
    assert {p for e in rh.events for p in e.pitches} == {57}
    assert {p for e in lh.events for p in e.pitches} == {64, 48}
    rep = verify_musicxml(to_musicxml(score))
    assert rep.errors == [] and {p for _, _, p in rep.events("P1", staff=2)} == {64, 48}


def test_grand_without_lower_splits_at_middle_c():
    d = piano_arrangement()
    d["parts"][0]["bars"][0]["lower"] = ""
    d["parts"][0]["bars"][0]["notes"] = "0:C3+E4+G4:4"
    _, _, parts, score = compiled_score(d)
    assert parts[0].lower_source is None
    rh, lh = score.parts[0].voices
    assert rh.events[0].pitches == (64, 67) and lh.events[0].pitches == (48,)


def test_meter_key_and_tempo_follow_the_arrangement():
    d = piano_arrangement(key="F", time_signature="3/4", tempo=90, measures=4,
                          chords=[{"bars": "1-4", "chords": "0:F 2:C7"}])
    d["parts"][0]["bars"] = [{"bars": "1-4", "notes": "0:A4:1 1:Bb4:1 2:C5:1", "lower": "0:F2:3"}]
    comp, res, _, score = compiled_score(d)
    assert comp.problems == []
    assert score.time_signature == TimeSignature(3, 4) and score.measure_count == 4
    assert abs(score.tempo - 90) < 0.01 and score.key == Key.parse("F")
    assert res.grid.measure_count == 4 and abs(res.duration - 8.0) < 1e-6
    assert verify_musicxml(to_musicxml(score)).errors == []


def test_compound_meter():
    d = piano_arrangement(time_signature="6/8", tempo=90, measures=2, chords=[{"bars": "1-2", "chords": "0:C"}])
    d["parts"][0]["bars"] = [{"bars": "1-2", "notes": "0:C5:1.5 1.5:E5:0.5 2:D5:0.5 2.5:C5:0.5", "lower": "0:C3:3"}]
    comp, _, _, score = compiled_score(d)
    assert comp.problems == [] and score.measure_count == 2 and score.ticks_per_bar == 36
    assert verify_musicxml(to_musicxml(score)).errors == []


def test_later_bar_entries_replace_earlier_ones():
    d = band_arrangement()
    comp = compile_arrangement(Arrangement.from_dict(d))
    flute = comp.parts[0].track.q_notes
    assert len(flute) == 12
    d["parts"][0]["bars"].append({"bars": "2", "notes": "0:C6:4", "lower": ""})
    flute = compile_arrangement(Arrangement.from_dict(d)).parts[0].track.q_notes
    assert [n.pitch for n in flute if 48 <= n.tick < 96] == [84] and len(flute) == 10


def test_chord_chart_holds_chords_until_the_next_change():
    d = piano_arrangement(chords=[{"bars": "1", "chords": "0:C"}, {"bars": "3", "chords": "2:G7 3:N.C."},
                                  {"bars": "5-8", "chords": "0:F"}])
    comp = compile_arrangement(Arrangement.from_dict(d))
    assert [(c.tick, c.dur, c.label()) for c in comp.chart] == [(0, 120, "C"), (120, 12, "G7"), (132, 60, "N.C."),
                                                                (192, 192, "F")]


def test_chart_before_the_first_chord_is_no_chord():
    d = piano_arrangement(chords=[{"bars": "2-8", "chords": "0:Am"}])
    comp = compile_arrangement(Arrangement.from_dict(d))
    assert comp.chart[0].chord is None and comp.chart[0].dur == 48 and comp.chart[1].label() == "Am"


@pytest.mark.parametrize("change,kind,fragment", [
    (lambda d: d["parts"][0].update(instrument="banjo"), "errors", "楽器 'banjo'"),
    (lambda d: d["parts"][0].update(notation="tab"), "issues", "対応していない"),
    (lambda d: d["parts"][0]["bars"][0].update(notes="0:C9:1"), "issues", "音域"),
    (lambda d: d["parts"][0]["bars"][0].update(bars="7-12"), "errors", "範囲外"),
    (lambda d: d["parts"][0]["bars"][0].update(notes="0:C5:1 1:XX:1"), "errors", "音名"),
    (lambda d: d["parts"][0]["bars"][0].update(notes="0.1:C5:1"), "issues", "丸めました"),
    (lambda d: d["parts"][0]["bars"][0].update(notes="0:C4+E4+G4+B4+D5+F5:4"), "issues", "5 音まで"),
    (lambda d: d["parts"][0].update(capo=3), "issues", "カポ"),
    (lambda d: d["parts"][0].update(role="drums"), "issues", "役割"),
    (lambda d: d.update(chords=[]), "issues", "chords"),
    (lambda d: d.update(key="H major"), "errors", "調"),
    (lambda d: d.update(time_signature="x/4"), "errors", "拍子"),
    (lambda d: d.update(tempo=999), "issues", "テンポ"),
    (lambda d: d.update(measures=0), "errors", "小節数"),
    (lambda d: d.update(parts=[]), "errors", "パートがありません"),
])
def test_problems_are_reported(change, kind, fragment):
    d = piano_arrangement()
    change(d)
    comp = compile_arrangement(Arrangement.from_dict(d))
    found = getattr(comp, kind)
    assert any(fragment in m for m in found), (found, comp.problems)


def test_monophonic_instruments_reject_chords():
    d = band_arrangement()
    d["parts"][0]["bars"][0]["notes"] = "0:C5+E5:4"
    comp = compile_arrangement(Arrangement.from_dict(d))
    assert any("単音楽器" in m and "小節 1" in m for m in comp.issues)


def test_lower_outside_a_grand_staff_is_merged_into_the_notes():
    d = band_arrangement()
    d["parts"][1]["bars"][0]["lower"] = "0:C2:4"
    comp = compile_arrangement(Arrangement.from_dict(d))
    guitar = comp.parts[1]
    assert any("lower" in m for m in comp.issues) and 36 in {n.pitch for n in guitar.track.q_notes}
    assert guitar.lower is None


def test_problem_lists_are_capped_per_part():
    d = piano_arrangement()
    d["parts"][0]["bars"] = [{"bars": str(b), "notes": "0:Q4:1 1:Q4:1", "lower": ""} for b in range(1, 9)]
    comp = compile_arrangement(Arrangement.from_dict(d))
    assert len(comp.errors) == 8 and comp.errors[6].endswith("ほか 10 件") and not comp.usable
    assert comp.errors[7].endswith("音がありません")


def test_unusable_parts_are_skipped_but_the_rest_renders():
    d = band_arrangement()
    d["parts"][0]["instrument"] = "banjo"
    comp, _, parts, score = compiled_score(d)
    assert len(parts) == 4 and comp.errors and len(score.parts) == 4


def test_part_ids_are_unique_and_tracks_named_after_the_part():
    comp = compile_arrangement(Arrangement.from_dict(band_arrangement()))
    ids = [p.config.id for p in comp.parts]
    assert len(set(ids)) == len(ids)
    assert comp.parts[0].track.label == "フルート" and comp.parts[0].track.engine == "claude"


def test_arrangement_result_has_timed_notes_and_saves(tmp_path):
    arr = Arrangement.from_dict(band_arrangement())
    comp = compile_arrangement(arr)
    res, parts = arrangement_result(arr, comp, {"title": "曲"})
    flute = res.track("arr1")
    assert flute.notes[0].start == 0.0 and abs(flute.notes[1].start - 0.6) < 1e-6  # 1 quarter at 100 BPM
    assert res.source == {"title": "曲", "arrangement": "バンド編成"}
    res.save(tmp_path / "r.json")  # the arranged result is an ordinary analysis result
    from msm.analysis.pipeline import AnalysisResult

    again = AnalysisResult.load(tmp_path / "r.json")
    assert build_score(again, parts).measure_count == 4


def test_arrangement_json_round_trip(tmp_path):
    arr = Arrangement.from_dict(band_arrangement())
    arr.meta = {"model": "m", "usage": {"output_tokens": 5}}
    path = arr.save(tmp_path / "a.arrangement.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "msm-arrangement/1"
    assert Arrangement.load(path) == arr


def test_from_dict_is_lenient():
    arr = Arrangement.from_dict({"title": 5, "tempo": "fast", "measures": "8", "parts": [{"bars": [{"bars": 2}]}, 7],
                                 "chords": "x"})
    assert arr.title == "5" and arr.tempo == 0.0 and arr.measures == 8 and arr.chords == []
    assert len(arr.parts) == 1 and arr.parts[0].bars[0].bars == "2"
    with pytest.raises(ValueError):
        Arrangement.from_dict({"format": "other/1"})
    with pytest.raises(ValueError):
        Arrangement.from_dict([1, 2])


# ============================================================================= builder hooks
def test_as_written_parts_skip_simplification():
    res = make_result({"vocals": ("melody", scale_melody(60, 32, 6))}, CHART)  # eighth notes
    base = dict(source="vocals", instrument="voice", notation="staff", difficulty=1)
    plain = build_score(res, [PartConfig(id="a", **base)])
    kept = build_score(res, [PartConfig(id="a", as_written=True, **base)])
    n_plain = len(plain.parts[0].voices[0].events)
    n_kept = len(kept.parts[0].voices[0].events)
    assert n_kept == len(res.track("vocals").q_notes) and n_plain < n_kept


def test_lower_source_is_validated():
    with pytest.raises(ValueError, match="大譜表"):
        PartConfig(id="a", source="vocals", instrument="guitar", notation="tab", lower_source="other").validate()
    with pytest.raises(ValueError, match="存在しない"):
        PartConfig(id="a", source="vocals", instrument="piano", notation="grand",
                   lower_source="nope").validate({"vocals": "melody"})
    with pytest.raises(ValueError, match="ドラム"):
        PartConfig(id="a", source="vocals", instrument="piano", notation="grand",
                   lower_source="drums").validate({"vocals": "melody", "drums": "drums"})


def test_arranger_credit_in_musicxml():
    _, _, _, score = compiled_score(piano_arrangement(), arranger="Claude", composer="作者")
    xml = to_musicxml(score)
    assert '<creator type="arranger">Claude</creator>' in xml and '<creator type="composer">作者</creator>' in xml
    assert score.to_dict()["arranger"] == "Claude"


# ============================================================================= arrange loop (fake Claude)
class FakeGenerator:
    model = "fake-model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def generate(self, system, messages, schema, progress=None):
        self.calls.append({"system": system, "messages": copy.deepcopy(messages), "schema": schema})
        r = self.replies.pop(0)
        if isinstance(r, Generation):
            return r
        text = r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)
        return Generation(text=text, stop_reason="end_turn", content=[{"type": "text", "text": text}],
                          usage={"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 10})


def test_arrange_first_try():
    gen = FakeGenerator(piano_arrangement())
    out = arrange(song(), ArrangeRequest(instruments=["piano"], difficulty=2), generator=gen)
    assert out.attempts == 1 and out.warnings == []
    assert out.usage == {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 10}
    assert out.arrangement.meta["model"] == "fake-model"
    assert out.arrangement.meta["request"]["difficulty"] == 2
    assert out.arrangement.meta["source"]["title"] == "test"
    assert out.parts[0].difficulty == 2 and out.parts[0].as_written
    call = gen.calls[0]
    assert call["system"] == SYSTEM_PROMPT and call["schema"] is ARRANGEMENT_SCHEMA
    first = call["messages"][0]
    assert first["role"] == "user" and first["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "# 編曲の依頼" in first["content"][0]["text"]
    score = build_score(out.result, out.parts, ScoreOptions())
    assert verify_musicxml(to_musicxml(score)).errors == []


def test_arrange_sends_problems_back_for_repair():
    bad = piano_arrangement()
    bad["parts"][0]["bars"][0]["notes"] = "0:C9:4"  # above the piano
    gen = FakeGenerator(bad, piano_arrangement())
    out = arrange(song(), ArrangeRequest(), ArrangeOptions(max_repairs=1), generator=gen)
    assert out.attempts == 2 and out.warnings == []
    msgs = gen.calls[1]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == [{"type": "text", "text": json.dumps(bad, ensure_ascii=False)}]
    assert "音域" in msgs[2]["content"] and "もう一度出力" in msgs[2]["content"]
    assert out.usage["input_tokens"] == 200


def test_arrange_keeps_the_best_version_when_repairs_run_out():
    worse = piano_arrangement()
    worse["parts"][0]["bars"][0]["notes"] = "0:C9:1 1:C9:1 2:Q:1"
    bad = piano_arrangement()
    bad["parts"][0]["bars"][0]["notes"] = "0:C9:4"
    out = arrange(song(), ArrangeRequest(), ArrangeOptions(max_repairs=1), generator=FakeGenerator(bad, worse))
    assert out.attempts == 2 and len(out.warnings) == 1 and "音域" in out.warnings[0]


def test_arrange_without_repairs_returns_the_first_version():
    bad = piano_arrangement()
    bad["parts"][0]["bars"][0]["notes"] = "0:C9:4"
    gen = FakeGenerator(bad)
    out = arrange(song(), ArrangeRequest(), ArrangeOptions(max_repairs=0), generator=gen)
    assert out.attempts == 1 and out.warnings and len(gen.calls) == 1


def test_arrange_recovers_from_unreadable_json():
    gen = FakeGenerator("{not json", piano_arrangement())
    out = arrange(song(), generator=gen)
    assert out.attempts == 2 and "JSON" in gen.calls[1]["messages"][2]["content"]


def test_arrange_asks_for_missing_instruments():
    with_flute = piano_arrangement()
    with_flute["parts"].append({"name": "フルート", "instrument": "flute", "notation": "staff", "role": "melody",
                                "capo": 0, "bars": [{"bars": "1-8", "notes": "0:G5:4", "lower": ""}]})
    gen = FakeGenerator(piano_arrangement(), with_flute)
    out = arrange(song(), ArrangeRequest(instruments=["piano", "flute"]), generator=gen)
    assert out.attempts == 2 and "フルート（flute）" in gen.calls[1]["messages"][2]["content"]
    assert {p.instrument for p in out.parts} == {"piano", "flute"}


def test_arrange_fails_when_nothing_is_usable():
    gen = FakeGenerator("{}", "[]")
    with pytest.raises(ArrangeError, match="楽譜にできませんでした"):
        arrange(song(), ArrangeRequest(), ArrangeOptions(max_repairs=1), generator=gen)


def test_arrange_refusal():
    gen = FakeGenerator(Generation(text="", stop_reason="refusal", refusal="理由"))
    with pytest.raises(ArrangeError, match="応じませんでした（理由）"):
        arrange(song(), generator=gen)


def test_arrange_truncated_output():
    with pytest.raises(ArrangeError, match="max-measures"):
        arrange(song(), generator=FakeGenerator(Generation(text='{"title": "x', stop_reason="max_tokens")))


def test_truncated_repair_keeps_the_previous_version():
    bad = piano_arrangement()
    bad["parts"][0]["bars"][0]["notes"] = "0:C9:4"
    gen = FakeGenerator(bad, Generation(text='{"ti', stop_reason="max_tokens"))
    out = arrange(song(), generator=gen)
    assert out.warnings and out.arrangement.title == "ピアノソロ"


@pytest.mark.parametrize("request_,options,fragment", [
    (ArrangeRequest(difficulty=9), ArrangeOptions(), "難易度"),
    (ArrangeRequest(instruments=["banjo"]), ArrangeOptions(), "banjo"),
    (ArrangeRequest(max_measures=0), ArrangeOptions(), "小節数"),
    (ArrangeRequest(), ArrangeOptions(effort="extreme"), "effort"),
    (ArrangeRequest(), ArrangeOptions(max_tokens=10), "max_tokens"),
    (ArrangeRequest(), ArrangeOptions(max_repairs=9), "修正"),
])
def test_arrange_rejects_bad_settings(request_, options, fragment):
    with pytest.raises(ArrangeError, match=fragment):
        arrange(song(), request_, options, generator=FakeGenerator())


def test_progress_messages():
    seen = []
    bad = piano_arrangement()
    bad["parts"][0]["bars"][0]["notes"] = "0:C9:4"
    arrange(song(), generator=FakeGenerator(bad, piano_arrangement()), progress=seen.append)
    assert seen[0].startswith("Claude に編曲を依頼") and "1 回目" in seen[1]


# ============================================================================= Anthropic SDK wrapper
class FakeStream:
    def __init__(self, message, chunks=("{", "}"), error=None):
        self.message, self.chunks, self.error = message, chunks, error

    def __enter__(self):
        if self.error is not None:
            raise self.error
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        yield from self.chunks

    def get_final_message(self):
        return self.message


class FakeClient:
    def __init__(self, message=None, error=None, chunks=("{", "}")):
        self.kwargs: dict = {}
        outer = self

        class _Messages:
            def stream(self, **kw):
                outer.kwargs = kw
                return FakeStream(message, chunks, error)

        self.messages = _Messages()


def _message(text: str, stop_reason: str = "end_turn", stop_details=None):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason, stop_details=stop_details,
        usage=SimpleNamespace(input_tokens=1200, output_tokens=3400, cache_read_input_tokens=0,
                              cache_creation_input_tokens=900))


def test_anthropic_request_shape():
    client = FakeClient(_message('{"a": 1}'))
    gen = AnthropicGenerator(client=client)
    messages = [{"role": "user", "content": "x"}]
    g = gen.generate("SYS", messages, ARRANGEMENT_SCHEMA)
    kw = client.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["max_tokens"] == 64000
    assert kw["system"] == [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]
    assert kw["output_config"] == {"effort": "high",
                                   "format": {"type": "json_schema", "schema": ARRANGEMENT_SCHEMA}}
    assert kw["messages"] is messages
    assert "thinking" not in kw and "tool_choice" not in kw and "temperature" not in kw
    assert g.text == '{"a": 1}' and g.stop_reason == "end_turn"
    assert g.usage == {"input_tokens": 1200, "output_tokens": 3400, "cache_read_input_tokens": 0,
                       "cache_creation_input_tokens": 900}
    assert g.content[0].type == "thinking"  # sent back unchanged in a repair round


def test_anthropic_options_are_passed_through():
    client = FakeClient(_message("{}"))
    AnthropicGenerator(model="claude-sonnet-5-5", effort="medium", max_tokens=20000, client=client).generate(
        "S", [], {})
    assert client.kwargs["model"] == "claude-sonnet-5-5" and client.kwargs["max_tokens"] == 20000
    assert client.kwargs["output_config"]["effort"] == "medium"


def test_anthropic_streaming_progress():
    seen = []
    client = FakeClient(_message("{}"), chunks=["x" * 1500] * 3)
    AnthropicGenerator(client=client).generate("S", [], {}, progress=seen.append)
    assert seen == ["編曲データを受信中… 3,000 文字"]


def test_anthropic_refusal_details():
    client = FakeClient(_message("", "refusal", SimpleNamespace(category=None, explanation="説明")))
    g = AnthropicGenerator(client=client).generate("S", [], {})
    assert g.stop_reason == "refusal" and g.refusal == "説明"


def test_anthropic_connection_error_is_mapped():
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    err = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    with pytest.raises(ArrangeError, match="接続できません"):
        AnthropicGenerator(client=FakeClient(error=err)).generate("S", [], {})


@pytest.mark.parametrize("status,cls_name,fragment", [(401, "AuthenticationError", "認証に失敗"),
                                                      (403, "PermissionDeniedError", "権限"),
                                                      (404, "NotFoundError", "見つかりません"),
                                                      (429, "RateLimitError", "利用上限"),
                                                      (400, "BadRequestError", "受け付けません"),
                                                      (529, "APIStatusError", "HTTP 529")])
def test_anthropic_status_errors_are_mapped(status, cls_name, fragment):
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(status, request=req, json={"type": "error", "error": {"type": "x", "message": "m"}})
    err = getattr(anthropic, cls_name)("m", response=resp, body=None)
    with pytest.raises(ArrangeError, match=fragment):
        AnthropicGenerator(client=FakeClient(error=err)).generate("S", [], {})


def test_missing_credentials_are_explained():
    err = TypeError('"Could not resolve authentication method. Expected either api_key or auth_token to be set."')
    with pytest.raises(ArrangeError) as e:
        AnthropicGenerator(client=FakeClient(error=err)).generate("S", [], {})
    assert str(e.value) == NO_CREDENTIALS and "ANTHROPIC_API_KEY" in NO_CREDENTIALS


def test_unrelated_errors_propagate():
    with pytest.raises(ZeroDivisionError):
        AnthropicGenerator(client=FakeClient(error=ZeroDivisionError())).generate("S", [], {})


# ============================================================================= CLI
@pytest.fixture
def analysis_json(tmp_path):
    path = tmp_path / "song.analysis.json"
    song().save(path)
    return path


@pytest.fixture
def fake_claude(monkeypatch):
    gens: list[FakeGenerator] = []

    def factory(*replies):
        def make(model, effort, max_tokens):
            gen = FakeGenerator(*replies)
            gen.model = model
            gen.settings = (model, effort, max_tokens)
            gens.append(gen)
            return gen

        monkeypatch.setattr(claude_mod, "make_generator",
                            lambda backend, model, effort="high", max_tokens=64_000: make(model, effort, max_tokens))
        return gens

    return factory


def test_cli_show_prompt_calls_no_api(analysis_json, capsys, fake_claude):
    gens = fake_claude()
    assert main(["arrange", str(analysis_json), "--show-prompt", "-i", "ジャズ風に", "--instrument", "piano"]) == 0
    out = capsys.readouterr().out
    assert "===== system =====" in out and "===== user =====" in out and "要望: ジャズ風に" in out
    assert gens == []


def test_cli_arrange_and_rerender(analysis_json, tmp_path, capsys, fake_claude):
    gens = fake_claude(piano_arrangement())
    out = tmp_path / "song.arranged.musicxml"
    assert main(["arrange", str(analysis_json), "-o", str(out), "--instrument", "piano", "--difficulty", "2",
                 "--effort", "medium", "--midi", str(tmp_path / "a.mid"), "-q"]) == 0
    assert gens[0].settings == ("claude-opus-5-5", "medium", 64000)
    text = capsys.readouterr().out
    assert "編曲: ピアノソロ" in text and "トークン: 入力 110（うちキャッシュ読込 10）/ 出力 50" in text
    assert out.exists() and (tmp_path / "a.mid").exists()
    xml = out.read_text(encoding="utf-8")
    assert verify_musicxml(xml).errors == [] and "test（ピアノソロ）" in xml and 'type="arranger">Claude<' in xml
    saved = tmp_path / "song.arrangement.json"
    assert saved.exists()
    meta = json.loads(saved.read_text(encoding="utf-8"))["meta"]
    assert meta["request"]["difficulty"] == 2 and meta["model"] == "claude-opus-5-5"

    # re-render from the saved arrangement: no analysis, no API call
    gens.clear()
    again = tmp_path / "again.musicxml"
    assert main(["arrange", str(saved), "-o", str(again), "--arranger", "", "--title", "別名"]) == 0
    assert gens == [] and again.exists()
    xml2 = again.read_text(encoding="utf-8")
    assert "別名" in xml2 and "arranger" not in xml2
    assert "編曲 JSON:" not in capsys.readouterr().out


def test_cli_rerender_uses_the_saved_or_the_given_difficulty(tmp_path):
    arr = Arrangement.from_dict(band_arrangement())
    arr.meta = {"request": {"difficulty": 4}, "source": {"title": "曲"}}
    path = arr.save(tmp_path / "band.arrangement.json")
    for extra, level in (([], 4), (["--difficulty", "1"], 1)):
        out = tmp_path / f"score{level}.json"
        assert main(["arrange", str(path), "-o", str(out), *extra]) == 0
        d = json.loads(out.read_text(encoding="utf-8"))
        assert {p["stats"]["difficulty"] for p in d["parts"]} == {level}
        assert d["title"] == "曲（バンド編成）" and d["arranger"] == "Claude"
        assert all(p["config"]["as_written"] for p in d["parts"])


def test_cli_default_names(analysis_json, tmp_path, monkeypatch, fake_claude):
    fake_claude(piano_arrangement())
    monkeypatch.chdir(tmp_path)
    assert main(["arrange", str(analysis_json), "-q"]) == 0
    assert (tmp_path / "song.arranged.musicxml").exists() and (tmp_path / "song.arrangement.json").exists()


def test_cli_save_arrangement_path(analysis_json, tmp_path, fake_claude):
    fake_claude(piano_arrangement())
    target = tmp_path / "keep"
    target.mkdir()
    assert main(["arrange", str(analysis_json), "-o", str(tmp_path / "x.mxl"), "--save-arrangement",
                 str(target / "mine.arrangement.json"), "-q"]) == 0
    assert (target / "mine.arrangement.json").exists() and (tmp_path / "x.mxl").exists()


def test_cli_arrange_error(analysis_json, capsys, fake_claude):
    fake_claude(Generation(text="", stop_reason="refusal"))
    assert main(["arrange", str(analysis_json), "-q"]) == 2
    assert "エラー: Claude がこの編曲依頼に応じませんでした" in capsys.readouterr().err


def test_cli_unknown_instrument(analysis_json, capsys, fake_claude):
    gens = fake_claude()
    assert main(["arrange", str(analysis_json), "--instrument", "banjo"]) == 2
    assert "banjo" in capsys.readouterr().err and gens == []


def test_cli_bad_arrangement_file(tmp_path, capsys):
    bad = tmp_path / "bad.arrangement.json"
    bad.write_text(json.dumps({"format": "msm-arrangement/1", "parts": []}), encoding="utf-8")
    assert main(["arrange", str(bad)]) == 2
    assert "パート" in capsys.readouterr().err


def test_cli_arrange_from_midi(make_song, tmp_path, fake_claude, capsys):
    from tests.test_pipeline import SCENARIOS, song_to_midi

    midi = song_to_midi(make_song(**SCENARIOS["pop"]), tmp_path / "pop.mid")
    fake_claude(piano_arrangement())
    assert main(["arrange", str(midi), "-o", str(tmp_path / "pop.musicxml"), "--save-analysis",
                 str(tmp_path / "pop.analysis.json"), "-q"]) == 0
    assert (tmp_path / "pop.analysis.json").exists() and (tmp_path / "pop.arrangement.json").exists()


# ============================================================================= live (billed, opt-in)
@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("MSM_CLAUDE_LIVE"), reason="Claude API を呼ぶテスト（MSM_CLAUDE_LIVE=1 で実行）")
def test_live_claude_arrangement():
    res = make_result({"vocals": ("melody", scale_melody(60, 8, 24))}, CHART[:4], measures=4)
    out = arrange(res, ArrangeRequest(instruments=["piano"], difficulty=2, max_measures=4),
                  ArrangeOptions(effort="low", max_tokens=16000))
    score = build_score(out.result, out.parts, ScoreOptions())
    assert verify_musicxml(to_musicxml(score)).errors == []
    assert any(p.instrument == "piano" for p in out.parts)
