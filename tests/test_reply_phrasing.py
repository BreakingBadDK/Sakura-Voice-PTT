import sys
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

import reply_phrasing as rp


class SentenceSplitTests(unittest.TestCase):
    def test_keeps_terminal_punctuation_and_closing_quotes(self):
        text = "「行くの？」って聞いた。……うん、行くよ！\n次だ。"
        self.assertEqual(rp.split_sentences(text), [
            "「行くの？」って聞いた。", "……うん、行くよ！", "次だ。",
        ])

    def test_ellipsis_alone_does_not_create_an_empty_sentence(self):
        self.assertEqual(rp.split_sentences("……"), [])
        self.assertEqual(rp.split_sentences("……本当？…そう。"), ["……本当？", "…そう。"])


class ReplyPhrasingTests(unittest.TestCase):
    def setUp(self):
        self.segments = [{
            "text": "……プラグイン、か。私の声に、もっと感情を乗せたいんだね。"
                    "それなら、今の区切りを、声の強さや速さに変えて渡すといいと思う。"
                    "……難しいことは、持ち主のほうで。私は、ちゃんと感情を込めて話すから。",
            "translation": "……插件吗。你是想让我的声音带更多感情吧。"
                           "那就把现在的分段，换成声音的强弱和语速传过去就好。"
                           "……难的部分，交给主人那边。我会好好把感情放进去说的。",
            "tone": "中性", "portrait": "", "suppressTts": False,
            "control": {"version": 1, "deferred": {"tone": "中性"}},
        }]

    def test_splits_long_paragraph_and_keeps_all_text(self):
        result = rp.split_reply_segments(self.segments)
        self.assertGreater(len(result), 1)
        self.assertEqual("".join(s["text"] for s in result), self.segments[0]["text"])
        self.assertEqual("".join(s["translation"] for s in result), self.segments[0]["translation"])
        self.assertTrue(all(len(s["text"]) <= rp.MAX_CHARS for s in result))
        self.assertTrue(all(s["tone"] == "中性" for s in result))
        # The first chunk must be short enough to start playback quickly.
        self.assertLess(len(result[0]["text"]), rp.MAX_CHARS)
        # Pose / face control belongs to the paragraph, not to every sentence.
        self.assertIn("control", result[0])
        self.assertTrue(all("control" not in s for s in result[1:]))

    def test_short_paragraph_is_untouched(self):
        segment = {"text": "……うん。", "translation": "……嗯。", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result, [segment])

    def test_mismatched_translation_falls_back_to_the_whole_paragraph(self):
        segment = {
            "text": "まず中に入って。霧の日は気をつけて。視界が悪いから。",
            "translation": "先进屋。雾天骑车要小心，视线不好。",
            "tone": "中性",
        }
        result = rp.split_reply_segments([segment])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], segment["text"])
        self.assertEqual(result[0]["translation"], segment["translation"])
        # A clear care cue may still direct the voice, without splitting text.
        self.assertIn(result[0]["tone"], {"中性", "请求"})

    def test_no_translation_still_splits(self):
        segment = {"text": "……自己紹介、か。ちゃんと言えるか、少し緊張する。"
                           "夜乃桜。『学園』横浜支部の生徒会長をしていた。……戦うことも、それなりに得意だよ。",
                   "translation": "", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertGreater(len(result), 1)
        self.assertEqual("".join(s["text"] for s in result), segment["text"])
        self.assertTrue(all(s["translation"] == "" for s in result))

    def test_empty_segment_list(self):
        self.assertEqual(rp.split_reply_segments([]), [])


class EmotionHintTests(unittest.TestCase):
    def test_warm_greeting_uses_the_shy_reference(self):
        segment = {"text": "……うん、おかえり。今日も、ずいぶん頑張ったんだね。",
                   "translation": "……嗯，欢迎回来。今天也辛苦了。", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertTrue(result)
        self.assertTrue(all(piece["tone"] == "害羞" for piece in result))

    def test_question_uses_the_request_reference(self):
        segment = {"text": "……大丈夫？", "translation": "……没事吗？", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result[0]["tone"], "请求")

    def test_model_chosen_emotion_is_not_overwritten(self):
        segment = {"text": "ありがとう。", "translation": "谢谢。", "tone": "不满"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result[0]["tone"], "不满")

    def test_plain_statement_stays_neutral(self):
        segment = {"text": "今日は晴れです。", "translation": "今天是晴天。", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result[0]["tone"], "中性")

    def test_gentle_reassurance_is_not_mislabeled_as_request(self):
        # 21:09 的真实回复曾把「もういいよ」误判为请求，用错参考音。
        segment = {"text": "だから、もういいよ。", "translation": "所以，已经没关系了。", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result[0]["tone"], "中性")

    def test_returning_affection_uses_the_shy_reference(self):
        segment = {"text": "でも、こうして戻ってきてくれた。", "translation": "但是，你还是这样回来了。", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result[0]["tone"], "害羞")

    def test_soft_reminder_uses_the_request_reference(self):
        segment = {"text": "次からは、一声かけてね。", "translation": "下次记得先跟我说一声哦。", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result[0]["tone"], "请求")

    def test_past_te_form_is_not_a_request(self):
        # 22:09 的真实语音回复中「ちゃんと食べて、ちゃんと帰ってきた」是
        # 已经发生的事，不能因为句中出现「食べて」就套上请求参考音。
        segment = {"text": "元日なのに、友達と遊んで、ちゃんと食べて、ちゃんと帰ってきた。",
                   "translation": "明明是元旦，还和朋友玩了，好好吃了饭，也好好回来了。", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result[0]["tone"], "中性")

    def test_explicit_surprise_wins_over_question_tie(self):
        segment = {"text": "えっ、本当？", "translation": "诶，真的吗？", "tone": "中性"}
        result = rp.split_reply_segments([segment])
        self.assertEqual(result[0]["tone"], "惊讶")


if __name__ == "__main__":
    unittest.main()
