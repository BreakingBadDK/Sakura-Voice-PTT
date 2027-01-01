"""Split a completed Sakura reply into speech-friendly segments.

Sakura paints a subtitle and speaks one TTS job per reply segment.  A single
segment is synthesised completely before its first sound is played, so a long
paragraph makes Sakura silent for many seconds (and its fragment padding adds
audible pauses).  Splitting every paragraph at sentence boundaries, into
chunks large enough that the *next* chunk's synthesis fits under the current
chunk's playback, lets Sakura start speaking after the first short chunk.

The translation is split at the same positions only when both sides have the
same sentence count; otherwise the original segment is left untouched.  Only
the first sub-segment keeps the visual ``control`` so a pose/face command is
not replayed for every sentence.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

SENTENCE_ENDINGS = "。！？!?"
CLOSING_MARKS = "」』）)]】”’\"'"
# Keep the next chunk close in size to the current one.  Measured on this
# machine each TTS request also costs ~0.7 s of fixed overhead, and a chunk
# needs enough playback time to cover the next chunk's synthesis.  With
# TARGET 24 the 19:41 emotional reply produced 21/33/25/32-char segments and
# a 4 s gap after the first one; splitting the longer sentences into ~16-char
# chunks (while keeping the same tail balancing) covered that synthesis.
#
# 2027-01-01: SakuraTTS now runs on DirectML (FP16).  The same 27-char phrase
# synthesized in 1.52 s instead of 3.36 s on CPU, so we can keep slightly
# longer chunks: TARGET 20 removed one tiny TTS job on the long test reply
# while still keeping a comfortable head start for the next sentence.
TARGET_CHARS = 20
# Do not create a chunk much longer than this, even if the neighbouring
# sentence is short enough to merge.  A single sentence longer than this is
# kept whole (only punctuation boundaries are used).
MAX_CHARS = 45
# A trailing short sentence is merged back when the result stays bounded.
TAIL_MIN_CHARS = 18

# Lightweight emotion direction for otherwise neutral chunks.  The character
# has real reference recordings for these tones; picking one changes the TTS
# reference and therefore the intonation, not just a display label.
_SHY_CUES = (
    "ありがとう", "うれしい", "嬉しい", "好き", "大好き", "会いたい", "寂しい", "さみしい",
    "寂しかっ", "さみしかっ", "会いたかっ", "嬉しかっ", "うれしかっ",
    "安心", "ほっと", "おかえり", "帰ってきて", "戻ってきて", "恥ずかし", "照れ", "ダーリン",
    "ふふ", "えへへ", "どきどき", "ドキドキ", "幸せ", "優しく", "やさしく", "甘え",
    "谢谢", "开心", "高兴", "喜欢", "想你", "害羞", "脸红", "爱你", "幸福", "温柔",
)
_REQUEST_CUES = (
    "お願い", "おねがい", "おいで", "拜托", "好不好", "好吗", "要不要", "告诉我", "陪我", "别走",
)
# Request forms such as 食べて / 待って / 見てて must be at the END of the
# sentence.  Matching them anywhere mislabeled statements such as
# "ちゃんと食べて、ちゃんと帰ってきた" (already happened) as a request in
# 22:09's live reply.
_REQUEST_ENDING = re.compile(
    r"(?:して|してね|してよ|してほしい|してくれ|してちょうだい|"
    r"飲んで|食べて|休んで|気をつけて|言って|待って|待ってて|見てて|"
    r"頑張って|座って|聞かせて|教えて|かけて|"
    r"おいで|お願い|おねがい|ください|ちょうだい|なさい|ないで|"
    r"てね|てよ|てください|てくれ|てほしい|てちょうだい)"
    r"[。！!？?…\s」』）)]*$"
)
_SURPRISE_CUES = (
    "えっ", "え？", "ええっ", "まさか", "すごい", "うわ", "わあ", "本当？", "うそ", "嘘",
    "びっくり", "驚い", "まじ",
    "诶", "咦", "哇", "居然", "竟然", "真的吗", "不会吧", "骗人",
)
_DISPLEASED_CUES = (
    "もうっ", "もう！", "もう、", "何で", "なんで", "どうして", "ひどい", "いじわる",
    "バカ", "ばか", "嫌い", "嫌だ", "やだ", "いやだ", "ぷん", "むっ", "呆れ", "あきれ",
    "哼", "讨厌", "真是的", "为什么", "怎么这样", "过分",
)


def _tone_hint(text: str, translation: str = "") -> str | None:
    """Return a confident emotional tone for a neutral chunk, or None.

    Only clear cues are used.  A calm explanatory sentence without any cue
    keeps the model's 中性 tone, so the rule cannot make every line dramatic.
    """
    combined = str(text or "") + "\n" + str(translation or "")
    text_only = str(text or "").strip()
    scores = {
        "害羞": sum(combined.count(cue) for cue in _SHY_CUES),
        "请求": sum(combined.count(cue) for cue in _REQUEST_CUES),
        "惊讶": sum(combined.count(cue) for cue in _SURPRISE_CUES),
        "不满": sum(combined.count(cue) for cue in _DISPLEASED_CUES),
    }
    if _REQUEST_ENDING.search(text_only):
        scores["请求"] += 2
    if "？" in text_only or "?" in text_only:
        scores["请求"] += 2
    best = max(scores.values())
    if best <= 0:
        return None
    # A question alone defaults to 请求, but an explicit surprised
    # interjection (えっ + 本当？) should not lose that tie to 请求.
    for tone in ("惊讶", "害羞", "不满", "请求"):
        if scores[tone] == best:
            return tone
    return None


def split_sentences(text: str) -> list[str]:
    """Return sentences keeping their terminal punctuation and closing quotes."""
    pieces: list[str] = []
    for raw_line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        buffer: list[str] = []
        index = 0
        length = len(line)
        while index < length:
            char = line[index]
            buffer.append(char)
            index += 1
            if char not in SENTENCE_ENDINGS:
                continue
            closed_quote = False
            while index < length and (line[index] in SENTENCE_ENDINGS or line[index] in CLOSING_MARKS):
                if line[index] in CLOSING_MARKS:
                    closed_quote = True
                buffer.append(line[index])
                index += 1
            # 「行くの？」って聞いた。 is one sentence: a quote followed by
            # more text is an embedded quotation, not the end of the sentence.
            if (closed_quote and index < length and line[index] not in SENTENCE_ENDINGS
                    and line[index] not in "…「『（(\"‘“"):
                continue
            pieces.append("".join(buffer).strip())
            buffer = []
        tail = "".join(buffer).strip()
        if tail:
            pieces.append(tail)
    return [piece for piece in pieces if piece and any(ch not in "。！？!?.…、，, 　　" for ch in piece)]


def _group_ranges(sentences: Sequence[str]) -> list[tuple[int, int]]:
    """Greedily group sentences into speech-friendly ranges [start, end)."""
    ranges: list[list[int]] = []
    current_start = 0
    current_len = 0
    for index, sentence in enumerate(sentences):
        if current_len and (current_len >= TARGET_CHARS or current_len + len(sentence) > MAX_CHARS):
            ranges.append([current_start, index])
            current_start = index
            current_len = 0
        current_len += len(sentence)
    ranges.append([current_start, len(sentences)])

    def size(item: Sequence[int]) -> int:
        return sum(len(sentences[index]) for index in range(item[0], item[1]))

    if len(ranges) >= 2 and size(ranges[-1]) < TAIL_MIN_CHARS:
        previous_size = size(ranges[-2])
        if len(ranges) >= 3 and previous_size + size(ranges[-1]) <= MAX_CHARS:
            # Not the opening chunk: folding a short tail into the previous
            # chunk avoids a tiny playback bit that cannot hide the next
            # paragraph's synthesis.
            ranges[-2][1] = ranges[-1][1]
            ranges.pop()
        elif (ranges[-1][1] - ranges[-1][0] == 1
              and ranges[-2][1] - ranges[-2][0] >= 2
              and size(ranges[-2]) > TARGET_CHARS):
            # The final two chunks are lopsided: move one sentence from the
            # first chunk to the last instead of bloating the opening chunk.
            ranges[-2][1] -= 1
            ranges[-1][0] -= 1
    return [(start, end) for start, end in ranges]


def split_reply_segments(segments: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return a new segment list; unchanged input is returned as a copy."""
    result: list[dict[str, Any]] = []
    for segment in segments:
        if not isinstance(segment, Mapping):
            continue
        text = segment.get("text", "")
        text_sentences = split_sentences(text) if isinstance(text, str) else []
        ranges = _group_ranges(text_sentences) if len(text_sentences) > 1 else []
        if len(ranges) < 2:
            result.append(dict(segment))
            continue
        translation = segment.get("translation", "")
        translation_sentences = split_sentences(translation) if isinstance(translation, str) and translation.strip() else []
        if translation_sentences and len(translation_sentences) != len(text_sentences):
            # The model condensed or rephrased the translation.  Splitting the
            # Japanese here would pair unrelated subtitle lines.
            result.append(dict(segment))
            continue
        for chunk_index, (start, end) in enumerate(ranges):
            piece = dict(segment)
            piece["text"] = "".join(text_sentences[start:end])
            if translation_sentences:
                piece["translation"] = "".join(translation_sentences[start:end])
            elif "translation" in piece:
                piece["translation"] = ""
            if chunk_index > 0:
                piece.pop("control", None)
            result.append(piece)
    return _add_emotion_hints(result)


def _add_emotion_hints(segments: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Give neutral chunks an emotional TTS reference when the text is clear."""
    result: list[dict[str, Any]] = []
    for segment in segments:
        piece = dict(segment)
        current = str(piece.get("tone") or "")
        if current in {"", "中性"}:
            hint = _tone_hint(str(piece.get("text") or ""), str(piece.get("translation") or ""))
            if hint:
                piece["tone"] = hint
            elif not current:
                piece["tone"] = "中性"
        result.append(piece)
    return result
