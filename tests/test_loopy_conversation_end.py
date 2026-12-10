"""Direct speech can end a turn without changing the task or alarm state."""

from types import SimpleNamespace
from threading import Event
import time
import unittest
from unittest.mock import Mock, call

from data_fusion.loopy_bargein import PCBargeInListener, interruption_text
from data_fusion.loopy_dialogue import ChatTurnBuffer
from data_fusion.loopy_voice import LoopyTranscriber, is_conversation_end
from scripts.run_loopy import _accept_recorded_text, _late_conversation_end


def heard(text, language, logprob=-.30):
    return dict(status="local_ai_transcribed", text=text, speech_detected=True,
                detected_language=language, quality=dict(min_avg_logprob=logprob,
                max_no_speech_prob=.02, vad_duration_seconds=1.1, audio_duration_seconds=1.3))


class ConversationEndTest(unittest.TestCase):
    def test_direct_requests_and_misaddressed_speech(self):
        phrases = (
            "算了不和你说话了", "我没在和你说话", "拜拜", "Loopy，算了，我不跟你说了。",
            "不好意思，我刚刚不是在跟你说话呀！", "我 沒有 在 和 你 說 話。",
            "我不是对你说的", "我不想跟你聊了", "我刚刚没跟你讲话", "你先别说话了",
            "不要再跟我说话了", "我先不聊了哈", "拜拜，Loopy", "再見", "停止聆听",
            "Sorry, I wasn’t talking to you, Loopy.", "I'm not speaking to you.",
            "That's all for now.", "Never mind, I don't want to talk anymore.",
            "That wasn't meant for you.", "Hey Loopy, please stop listening.",
            "Could you please end this conversation?", "Bye bye!",
            "你闭嘴吧", "我没有在和你说话", "我不想和你说话", "你閉嘴吧！",
            "我没有再和你说话", "拜 by", "拜 Bye", "Bye 拜！",
            "哎呀，你先安静一下吧", "你闭嘴吧，我没在跟你讲话", "我不想和你继续聊了",
            "Loopy，請你閉嘴", "我沒有在跟妳說話", "你闭嘴，闭嘴吧。",
            "Shut up!", "Could you please be quiet?", "Please leave me alone.",
        )
        for phrase in phrases:
            with self.subTest(phrase=phrase):
                self.assertTrue(is_conversation_end(phrase))
                self.assertTrue(LoopyTranscriber._clear_intent(phrase))

    def test_stop_listening_and_declining_a_conversation(self):
        for phrase in (
            "我不想说了", "我已经不想和你说话了", "我现在真的不想再跟你聊天了",
            "我不太想和你交流", "我不想跟你继续聊下去了", "我不想和 Loopy 讲话了",
            "我不想理你了", "我没叫你", "我又没在跟你说话", "我不是在和你讲话，我在自言自语。",
            "请停止听我说话", "请停止监听", "你别再听我说了", "别继续听我讲话了",
            "我不想让你再听我说话了", "我想让你停止听我说话", "你可以不再听我说话了吗？",
            "你能不能别再听了", "不要再理我了", "不要打扰我", "你不用再回复我了",
            "我不想和你说话了，你不要再听我说话了。", "我不想和你说话了别再听了",
            "闭嘴，我没跟你说话", "你闭嘴 闭嘴", "别听了 别听了", "我不想跟你说话 你别听了",
            "我不想和你说话了，你就不要再听了", "露比，我不想跟你说话了",
            "我 現 在 不 想 再 跟 妳 講 話 了。", "別再繼續聽我說話了。",
            "请你闭咀", "你必嘴吧！", "我不想跟你说画了", "我没再和你说华",
            "I don't want to speak with you anymore.", "I don't want to keep talking to you.",
            "I don't feel like chatting right now.", "I'm done speaking to you.",
            "I want you to stop listening.", "I don't want you to listen to me anymore.",
            "Don't listen to me anymore.", "Let's stop talking.", "I no longer want to chat.",
            "Loopy, stop listening. I don't want to talk to you.",
            "I want to stop this conversation.", "Stop listening and leave me alone.",
            "Loopy I am not talking to you stop listening",
            "I dont wanna talk to you.", "I don ’ t want to speak to you.", "Im not talking to you",
        ):
            with self.subTest(phrase=phrase):
                self.assertTrue(is_conversation_end(phrase))
                self.assertTrue(LoopyTranscriber._clear_intent(phrase))

    def test_context_quotes_negation_and_other_controls_are_not_exits(self):
        for phrase in (
            "", "算了", "Loopy", "不要结束对话", "我没说不跟你聊了", "我没说拜拜",
            "不是不和你说话了", "他说我没在和你说话", "“我没在和你说话”",
            "帮我翻译：算了，不和你说话了", "拜拜是什么意思", "我没在和你说话吗？",
            "怎么结束对话？", "取消闹钟", "五分钟以后提醒我跟同学说拜拜", "结束专注模式",
            "Don't stop listening.", "How do I end this conversation?", "I said goodbye.",
            "He wasn't talking to you.", "'Bye!'", "Set a timer for 5 minutes, bye.",
            "We aren't done talking yet.", "Stop the alarm", "Exit focus mode.",
            "你不要闭嘴", "请帮我翻译，闭嘴吧", "我不想和你说话是什么意思？",
            "我没有在和你说话吗", "他说你闭嘴吧", "我没让你闭嘴", "怎么让你安静一点？",
            "How do you say shut up?", "Don't be quiet", "我不想和你说话剧的事",
            "我不想和他说话", "我还想跟你聊", "我不想让你停止听我说话", "我不是不想和你说话",
            "他说他不想和你说话了", "我刚才说的是别再听了", "帮我翻译，别再听我说话了。",
            "别再听我说话了是什么意思", "我不想理你了吗？", "不要停止监听", "你不能停止听我说话",
            "我不想和你说画展的事", "我不想说了，但是我还有个问题", "请问，停止听我说话是什么意思",
            "I don't want you to stop listening.", "Don't stop talking to me.",
            "She doesn't want to talk to you.", "I don't want to speak about this.",
            "What does stop listening mean?", "I said, stop listening.", "Stop listening to the radio.",
            "“I don't feel like chatting right now.”", "I don't want to speak to him.",
        ):
            with self.subTest(phrase=phrase):
                self.assertFalse(is_conversation_end(phrase))

    def test_interruption_preserves_contractions_and_blocks_quotes_echo_and_unclear_audio(self):
        for phrase, lang in (("算了，不和你说话了。", "zh-CN"), ("我没在和你说话", "zh-CN"),
                             ("我不想让你再听我说话了", "zh-CN"), ("我不想跟你说画了", "zh-CN"),
                             ("Stop listening, I don't want to talk to you.", "en-US"),
                             ("I wasn't talking to you.", "en-US"), ("I’m not talking to you.", "en-US")):
            with self.subTest(phrase=phrase):
                reply = "It's nearly lunchtime."
                self.assertEqual(interruption_text(heard(phrase, lang), reply), phrase)
                self.assertIsNone(interruption_text(heard(phrase, lang, -.51), reply))
                self.assertIsNone(interruption_text(heard(phrase, lang), phrase))
                self.assertIsNone(interruption_text(heard(f'“{phrase}”', lang), reply))

    def test_local_intent_does_not_require_second_language_decode(self):
        decoder = Mock()
        decoder.transcribe.return_value = heard("我没在和你说话", "zh-CN")
        result = LoopyTranscriber(decoder).transcribe(b"mock", language="auto")
        self.assertEqual(result["text"], "我没在和你说话")
        decoder.transcribe.assert_called_once()

    def test_local_interrupt_retry_only_accepts_a_clear_exit(self):
        unsure = dict(status='unheard', reason='local_language_uncertain', speech_detected=True)
        for phrase, expected in [('你闭嘴吧', '你闭嘴吧'), ('我正在做作业', None)]:
            decoder = Mock()
            decoder.transcribe.side_effect = [unsure, heard(phrase, 'zh-CN')]
            decoded = LoopyTranscriber(decoder).transcribe_interruption(b'voice')
            self.assertEqual(interruption_text(decoded, "How is your robot?"), expected)

    def test_exit_survives_split_transcript(self):
        for first, second in [('你闭', '嘴吧'), ('我没有', '在和你说话'), ('我不想', '和你说话'),
                              ('不要再听', '我说话了'), ('我不想和你说话了', '你别听了')]:
            turn = ChatTurnBuffer(.5)
            turn.append(first, 'zh-CN', 1)
            turn.append(second, 'zh-CN', 1.2)
            self.assertTrue(is_conversation_end(turn.take_ready(2)[1]))

    def test_final_words_survive_playback_ending_while_asr_runs(self):
        for phrase in ('你闭嘴吧', '我没有在和你说话', '我不想和你说话', '还想再听一个故事'):
            decoding, finish = Event(), Event()
            def transcribe(wav):
                decoding.set()
                finish.wait(2)
                return heard(phrase, 'zh-CN')
            decoder = SimpleNamespace(transcribe_interruption=transcribe)
            listener = PCBargeInListener(decoder, capture=lambda **kw: dict(status='captured', wav_bytes=b'voice'))
            listener.start()
            try:
                listener.arm(4, 'Here is another joke.')
                self.assertTrue(decoding.wait(1))
                listener.playback_finished()
                finish.set()
                deadline = time.monotonic() + 1
                while listener._pending is None and time.monotonic() < deadline:
                    time.sleep(.005)
                self.assertIsNotNone(listener._pending)
                item = listener.poll()
                if phrase == '还想再听一个故事':
                    self.assertIsNone(item)
                else:
                    self.assertIsNotNone(item)
                    state = dict(input_open=True, speaking=False)
                    self.assertTrue(_late_conversation_end(item, None, state, newer_speech=False))
                    tail = dict(input_open=False, reply_preparing=True, speaking=False)
                    self.assertTrue(_late_conversation_end(item, None, tail, newer_speech=False))
                    self.assertFalse(_late_conversation_end(item, None, tail, newer_speech=True))
                    self.assertFalse(_late_conversation_end(item, None, {}, newer_speech=False))
                    self.assertFalse(_late_conversation_end(item, None, state, newer_speech=True))
                    self.assertFalse(_late_conversation_end(item, None, state | dict(alarm_active=True), newer_speech=False))
                    self.assertFalse(_late_conversation_end(item, dict(revision=5, started=True), state, newer_speech=False))
                self.assertIsNone(listener.poll())
            finally:
                finish.set()
                listener.close()

    def test_pc_and_board_exit_without_forwarding_to_chat_or_stopping_focus(self):
        for mode in ("focus", "daily"):
            for seq in (None, 8):
                for phrase in ("算了不和你说话了", "你闭嘴吧", "我没有在和你说话", "我不想和你说话"):
                    client, reply, clear, close, chat = (Mock() for _ in range(5))
                    state = dict(stream_id=1, task_revision=3, run_mode=mode,
                                 recording={"seq": seq}, voice_language="zh-CN")
                    client.state.return_value = state
                    _accept_recorded_text(
                        client, SimpleNamespace(language="en-US"), heard(phrase, "zh-CN"),
                        state, seq, Mock(), question=None, memory=Mock(), previous_language="zh-CN",
                        reply=reply, action_taken=clear, on_conversation_end=close, accept_pc_chat=chat)
                    sent = client.form.call_args_list
                    self.assertEqual(sent[0].args, ("/api/mic/test",))
                    self.assertEqual(sent[0].kwargs["action"], "exit")
                    self.assertEqual(sent[1:], [] if seq is None else [call("/api/mic/ack", seq=seq)])
                    client.event.assert_not_called()
                    client.voice_text.assert_not_called()
                    reply.assert_not_called()
                    chat.assert_not_called()
                    close.assert_called_once()
                    clear.assert_called_once()
