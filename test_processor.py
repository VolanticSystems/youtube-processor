"""Unit tests for processor.py — pure logic functions (no network calls)."""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from processor import (
    build_condensed_transcript,
    extract_video_id,
    fmt_ts,
    generate_raw_transcript_html,
    group_chapters,
    insert_transcript_dropdowns,
    parse_chapter_group_output,
)
import processor
from windowed_summary import (
    context_blocks,
    drop_repeats,
    generate_windowed_summary,
    strip_fences,
    window_transcript_text,
)


# ============================================================
# fmt_ts
# ============================================================

class TestFmtTs:
    def test_zero_seconds(self):
        assert fmt_ts(0) == "00:00"

    def test_seconds_only(self):
        assert fmt_ts(45) == "00:45"

    def test_minutes_and_seconds(self):
        assert fmt_ts(125) == "02:05"

    def test_exactly_one_hour(self):
        assert fmt_ts(3600) == "1:00:00"

    def test_hours_minutes_seconds(self):
        assert fmt_ts(3661) == "1:01:01"

    def test_large_value(self):
        assert fmt_ts(7384) == "2:03:04"

    def test_float_input_truncated(self):
        assert fmt_ts(90.7) == "01:30"

    def test_negative_wraps(self):
        # Negative values aren't expected but shouldn't crash
        result = fmt_ts(-1)
        assert isinstance(result, str)


# ============================================================
# extract_video_id
# ============================================================

class TestExtractVideoId:
    def test_standard_url(self):
        assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_short_url(self):
        assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_embed_url(self):
        assert extract_video_id("https://www.youtube.com/v/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_bare_id(self):
        assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_url_with_extra_params(self):
        assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=120s") == "dQw4w9WgXcQ"

    def test_invalid_url_returns_none(self):
        assert extract_video_id("https://www.google.com") is None

    def test_empty_string(self):
        assert extract_video_id("") is None

    def test_id_with_hyphens_and_underscores(self):
        assert extract_video_id("PM9rgDBX9u0") == "PM9rgDBX9u0"


# ============================================================
# build_condensed_transcript
# ============================================================

class TestBuildCondensedTranscript:
    def test_single_segment(self):
        segments = [{"start": 0, "duration": 5, "text": "Hello world"}]
        result = build_condensed_transcript(segments)
        assert len(result) == 1
        assert "[00:00]" in result[0]
        assert "Hello world" in result[0]

    def test_groups_within_30s(self):
        segments = [
            {"start": 0, "duration": 5, "text": "First"},
            {"start": 10, "duration": 5, "text": "Second"},
            {"start": 20, "duration": 5, "text": "Third"},
        ]
        result = build_condensed_transcript(segments)
        assert len(result) == 1
        assert "First" in result[0] and "Second" in result[0] and "Third" in result[0]

    def test_splits_at_30s_boundary(self):
        segments = [
            {"start": 0, "duration": 5, "text": "Block one"},
            {"start": 35, "duration": 5, "text": "Block two"},
        ]
        result = build_condensed_transcript(segments)
        assert len(result) == 2
        assert "Block one" in result[0]
        assert "Block two" in result[1]
        assert "[00:00]" in result[0]
        assert "[00:35]" in result[1]

    def test_timestamp_format(self):
        segments = [{"start": 605, "duration": 5, "text": "Ten minutes in"}]
        result = build_condensed_transcript(segments)
        assert "[10:05]" in result[0]


# ============================================================
# group_chapters
# ============================================================

class TestGroupChapters:
    def test_empty_chapters(self):
        assert group_chapters([], 600) == []

    def test_single_chapter(self):
        chapters = [{"start": 0, "title": "Intro"}]
        result = group_chapters(chapters, 300)
        assert len(result) == 1
        assert len(result[0]) == 1

    def test_chapters_within_target(self):
        chapters = [
            {"start": 0, "title": "Part 1"},
            {"start": 60, "title": "Part 2"},
            {"start": 120, "title": "Part 3"},
        ]
        result = group_chapters(chapters, 300, target_minutes=8)
        # All 3 chapters fit within 5 minutes (300s), under 8-min target
        assert len(result) == 1

    def test_chapters_split_across_groups(self):
        chapters = [
            {"start": 0, "title": "Part 1"},
            {"start": 600, "title": "Part 2"},
            {"start": 1200, "title": "Part 3"},
        ]
        result = group_chapters(chapters, 1800, target_minutes=8)
        # Each chapter is ~10 min, so they should split
        assert len(result) >= 2

    def test_all_chapters_accounted_for(self):
        chapters = [
            {"start": 0, "title": "A"},
            {"start": 300, "title": "B"},
            {"start": 900, "title": "C"},
            {"start": 1500, "title": "D"},
        ]
        result = group_chapters(chapters, 2000, target_minutes=8)
        total = sum(len(g) for g in result)
        assert total == 4


# ============================================================
# parse_chapter_group_output
# ============================================================

class TestParseChapterGroupOutput:
    def test_basic_parsing(self):
        content = """<!-- CHAPTER: Introduction -->
<!-- SUMMARY -->
<ul><li>Key point 1</li></ul>
<!-- /SUMMARY -->
<!-- TRANSCRIPT -->
<span id="t0" class="ts-anchor"></span><p>Hello everyone.</p>
<!-- /TRANSCRIPT -->"""

        group = [{"title": "Introduction", "start": 0, "end": 120}]
        result = parse_chapter_group_output(content, group, "test123")
        assert len(result) == 1
        assert result[0]["title"] == "Introduction"
        assert "Key point 1" in result[0]["summary"]

    def test_multiple_chapters(self):
        content = """<!-- CHAPTER: Intro -->
<!-- SUMMARY -->
<ul><li>Point A</li></ul>
<!-- /SUMMARY -->
<!-- TRANSCRIPT -->
<span id="t0" class="ts-anchor"></span><p>First part.</p>
<!-- /TRANSCRIPT -->
<!-- CHAPTER: Main -->
<!-- SUMMARY -->
<ul><li>Point B</li></ul>
<!-- /SUMMARY -->
<!-- TRANSCRIPT -->
<span id="t120" class="ts-anchor"></span><p>Second part.</p>
<!-- /TRANSCRIPT -->"""

        group = [
            {"title": "Intro", "start": 0, "end": 120},
            {"title": "Main", "start": 120, "end": 300},
        ]
        result = parse_chapter_group_output(content, group, "test123")
        assert len(result) == 2
        assert result[0]["title"] == "Intro"
        assert result[1]["title"] == "Main"

    def test_missing_chapters_filled(self):
        content = """<!-- CHAPTER: Only One -->
<!-- SUMMARY -->
<ul><li>Solo</li></ul>
<!-- /SUMMARY -->
<!-- TRANSCRIPT -->
text
<!-- /TRANSCRIPT -->"""

        group = [
            {"title": "Only One", "start": 0, "end": 60},
            {"title": "Missing", "start": 60, "end": 120},
        ]
        result = parse_chapter_group_output(content, group, "test123")
        assert len(result) == 2
        assert result[1]["title"] == "Missing"
        assert result[1]["summary"] == ""


# ============================================================
# generate_raw_transcript_html
# ============================================================

class TestGenerateRawTranscriptHtml:
    def test_basic_output(self):
        segments = [
            {"start": 0, "duration": 5, "text": "Hello"},
            {"start": 5, "duration": 5, "text": "World"},
        ]
        result = generate_raw_transcript_html("test123", segments)
        assert '<p id="t0">' in result
        assert "Hello" in result
        assert "World" in result
        assert "test123" in result  # video_id in links

    def test_30s_block_grouping(self):
        segments = [
            {"start": 0, "duration": 5, "text": "A"},
            {"start": 10, "duration": 5, "text": "B"},
            {"start": 40, "duration": 5, "text": "C"},
        ]
        result = generate_raw_transcript_html("test123", segments)
        # First two segments should be in one <p>, third in another
        assert result.count("<p id=") == 2

    def test_chapter_headers_inserted(self):
        segments = [
            {"start": 0, "duration": 5, "text": "Before"},
            {"start": 60, "duration": 5, "text": "After"},
        ]
        chapters = [{"start": 30, "title": "Chapter One"}]
        result = generate_raw_transcript_html("test123", segments, chapters)
        assert "Chapter One" in result
        assert '<h3 class="chapter">' in result

    def test_timestamp_links(self):
        segments = [{"start": 125, "duration": 5, "text": "Test"}]
        result = generate_raw_transcript_html("test123", segments)
        assert "t=125s" in result
        assert "[02:05]" in result


# ============================================================
# insert_transcript_dropdowns
# ============================================================

class TestInsertTranscriptDropdowns:
    def test_dropdowns_inserted(self):
        summary = '<h1>Title</h1>\n<h2>Section <a href="https://www.youtube.com/watch?v=test&t=0s">[0:00]</a></h2>\n<p>Content</p>'
        chapter_data = [{
            "start": 0,
            "end": 120,
            "edited_paragraphs": ["<p>Edited text</p>"],
        }]
        segments = [{"start": 0, "duration": 5, "text": "Raw text here"}]

        result = insert_transcript_dropdowns(summary, chapter_data, segments, "test")
        assert "Transcript excerpt - edited" in result
        assert "Transcript excerpt - raw" in result
        assert "Raw text here" in result

    def test_no_chapters_no_crash(self):
        summary = '<h1>Title</h1>\n<p>No sections here</p>'
        result = insert_transcript_dropdowns(summary, [], [], "test")
        assert "Title" in result


# ============================================================
# Joining the pieces of a windowed summary
# ============================================================

def _point(t, text):
    return f'<li><a href="https://www.youtube.com/watch?v=x&t={t}s">[0:00]</a> {text}</li>\n'


class TestPieceJoins:
    ERRORS = "Testing found the old parser made about 1,000 times more errors than the new one, too many to repair by hand."

    def test_repeat_across_a_join_is_removed(self):
        first = "<ul>" + _point(890, self.ERRORS) + "</ul>"
        second = "<ul>" + _point(900, "Testing found the old parser made 1,000 times more errors.") + _point(960, "Release builds then ran twice as fast on older machines.") + "</ul>"
        out = drop_repeats(first, second)
        assert "old parser" not in out and "Release builds" in out

    def test_different_points_are_kept(self):
        first = "<ul>" + _point(890, self.ERRORS) + "</ul>"
        second = "<ul>" + _point(900, "Release builds then ran twice as fast on older machines.") + "</ul>"
        assert drop_repeats(first, second) == second

    def test_same_words_far_apart_are_kept(self):
        second = "<ul>" + _point(1500, self.ERRORS) + "</ul>"
        assert drop_repeats("<ul>" + _point(890, self.ERRORS) + "</ul>", second) == second

    def test_context_is_one_minute_each_side_without_own_text(self):
        segs = [{"start": float(i * 10), "duration": 10.0, "text": f"w{i}"} for i in range(30)]
        words = context_blocks(segs, 100, 200).split()
        assert [w for w in words if w[0] == "w" and w[1:].isdigit()] == [f"w{i}" for i in (4, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25)]

    def test_markdown_bold_becomes_html(self):
        assert strip_fences("<li>a **b c** d</li>") == "<li>a <strong>b c</strong> d</li>"
        assert strip_fences("<li>for two weeks**, then rest</li>") == "<li>for two weeks, then rest</li>"
        assert strip_fences("<li>2**3 is 8</li>") == "<li>2**3 is 8</li>"

    def test_overview_is_written_from_every_point(self):
        segments = [{"start": float(t), "duration": 5.0, "text": "words"} for t in range(0, 1800, 5)]
        prompts = []

        def model(messages, max_tokens, purpose, label):
            prompts.append(messages[0]["content"])
            n = len(prompts)
            return f"<h2>Part {n}</h2><ul>" + _point((n - 1) * 900 + 60, f"Finding number {n} about subject {n}.") + "</ul>", {}

        generate_windowed_summary("x", "Title", segments, {}, model)
        assert "Finding number 1" in prompts[-1] and "Finding number 2" in prompts[-1]


class TestChapterText:
    def test_text_before_first_marker_is_kept(self):
        group = [{"title": "A", "start": 50, "end": 90}]
        out = parse_chapter_group_output('<!-- CHAPTER: A --><!-- SUMMARY --><ul></ul><!-- /SUMMARY --><!-- TRANSCRIPT --><p>keep me</p><span id="t64" class="ts-anchor"></span>rest<!-- /TRANSCRIPT -->', group, "v")
        assert "keep me" in out[0]["edited_paragraphs"][0]

    def test_skipped_chapter_does_not_shift_the_others(self):
        group = [{"title": "A", "start": 0, "end": 50}, {"title": "B", "start": 50, "end": 90}]
        out = parse_chapter_group_output("<!-- CHAPTER: B --><!-- SUMMARY --><ul><li>b</li></ul><!-- /SUMMARY --><!-- TRANSCRIPT -->text b<!-- /TRANSCRIPT -->", group, "v")
        assert out[0]["summary"] == "" and "b" in out[1]["summary"] and 'id="t50"' in out[1]["edited_paragraphs"][0]


class TestRepeatsKeepRealPoints:
    FIRST = "<ul>" + _point(890, "The cache rewrite in 2019 reduced average page load times by 12% in the pilot group.") + "</ul>"

    @pytest.mark.parametrize("text", [
        "The cache rewrite did not reduce average page load times in the pilot group.",
        "The cache rewrite in 2021 reduced average page load times by 30% in the pilot group.",
        "The cache rewrite in the pilot group reduced server memory use and simplified deployment.",
    ])
    def test_kept(self, text):
        second = "<ul>" + _point(920, text) + "</ul>"
        assert drop_repeats(self.FIRST, second) == second


class TestBulletTimes:
    def test_small_slip_is_corrected_and_far_time_left_alone(self):
        html = '<li><a href="https://x/watch?v=x&t=%ds">'
        assert "t=120s" in processor.snap_bullet_times(html % 130, [30, 120])
        assert "t=700s" in processor.snap_bullet_times(html % 700, [30, 120])


def test_voice_labels_reach_the_model():
    segs = [{"start": 0.0, "duration": 5.0, "text": "a", "speaker": "SPEAKER_00"}, {"start": 5.0, "duration": 5.0, "text": "b", "speaker": "SPEAKER_01"}]
    assert window_transcript_text(segs) == "[00:00] [SPEAKER_00] a [SPEAKER_01] b"


class TestModelCalls:
    """call_openrouter against a fake network: nothing incomplete may be returned as an answer."""

    def run(self, monkeypatch, answers):
        sent, logged, queue = [], [], list(answers)

        class Response:
            status_code = 200

            def __init__(self, chunks):
                self.chunks = chunks

            def iter_lines(self):
                for chunk in self.chunks:
                    yield ("data: " + json.dumps(chunk, ensure_ascii=False)).encode("utf-8")

        def post(*args, **kwargs):
            sent.append(kwargs["json"]["max_tokens"])
            return Response(queue.pop(0))

        monkeypatch.setattr(processor.requests, "post", post)
        monkeypatch.setattr(processor, "get_api_key", lambda: "x")
        monkeypatch.setattr(processor, "get_pricing", lambda m: None)
        monkeypatch.setattr(processor, "log_api_call", lambda *a: logged.append(a))
        monkeypatch.setattr(processor.time, "sleep", lambda s: None)
        try:
            result = processor.call_openrouter("m", [{"role": "user", "content": "x"}], 10, purpose="t")[0]
        except RuntimeError as e:
            result = e
        return result, sent, logged

    @staticmethod
    def chunk(text, finish=None):
        return [{"choices": [{"delta": {"content": text}, "finish_reason": finish}], "usage": {"cost": 0.01}}]

    def test_cut_off_answer_is_logged_and_retried_with_more_room(self, monkeypatch):
        result, sent, logged = self.run(monkeypatch, [self.chunk("half", "length"), self.chunk("whole", "stop")])
        assert result == "whole" and sent[1] == 2 * sent[0] and len(logged) == 2

    def test_always_cut_off_stops_after_one_retry(self, monkeypatch):
        result, sent, logged = self.run(monkeypatch, [self.chunk("half", "length")] * 3)
        assert isinstance(result, RuntimeError) and len(sent) == len(logged) == 2

    @pytest.mark.parametrize("finish", [None, "error"])
    def test_unfinished_stream_is_never_an_answer(self, monkeypatch, finish):
        assert isinstance(self.run(monkeypatch, [self.chunk("half", finish)] * 3)[0], RuntimeError)
        assert self.run(monkeypatch, [self.chunk("half", finish), self.chunk("whole", "stop")])[0] == "whole"

    def test_unusual_characters_survive(self, monkeypatch):
        assert self.run(monkeypatch, [self.chunk("caf\u00e9 one\u2028two \u2014 three", "stop")])[0] == "caf\u00e9 one\u2028two \u2014 three"

