"""段内批量推理测试 - 批量提示词模板 / analyze_batch 逐条对齐与条数校验"""

import asyncio
import json
import os

import pytest

from danmaku_analyzer.llm_client import LLMClient
from danmaku_analyzer.llm_config import get_llm_settings
from danmaku_analyzer.llm_models import ConsensusLevel
from danmaku_analyzer.prompt_builder import PromptBuilder


class _FakeBackend:
    """假 LLM 后端：实现 LLMBackend 协议的 complete 接口，按序消费 payload 队列"""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.call_count = 0
        self.captured_kwargs = None

    async def complete(self, **kwargs):
        self.captured_kwargs = kwargs
        self.call_count += 1
        payload = self.payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return payload


_FakeAsyncClient = _FakeBackend  # 旧名别名，注入点无需改动


def _item(emotion="positive", label="expression"):
    return {
        "emotion": {"label": emotion, "confidence": 0.9},
        "cooperative_principle": {"violated": False, "maxim": None},
        "interaction_type": {"label": label, "confidence": 0.8},
        "orthography": {"status": "standard", "confidence": 0.9},
    }


def _complex_payload(items):
    return json.dumps({"items": items})


def _simple_payload(n):
    return json.dumps({"items": [
        {"sentence_function": {"label": "assertion", "confidence": 0.9}} for _ in range(n)
    ]})


class TestBatchPrompts:

    def test_prompt_version_bumped(self):
        assert get_llm_settings().PROMPT_VERSION == "v2.4.0"

    def test_complex_batch_template(self):
        builder = PromptBuilder()
        pc = builder.build_complex_prompt_batch(
            "鬼畜", ["梗"], [("弹幕一", "语境一"), ("弹幕二", None)]
        )
        assert "【鬼畜】" in pc.system_prompt
        # 正字法指令与宁可误判准则保留
        assert "community_variant" in pc.system_prompt
        assert "宁可误判" in pc.system_prompt
        # 批量输出格式与条数约束
        assert '"items"' in pc.system_prompt
        assert "完全一致" in pc.system_prompt
        assert "【第1条】" in pc.user_prompt and "【第2条】" in pc.user_prompt
        assert "弹幕一" in pc.user_prompt and "语境一" in pc.user_prompt
        assert "共 2 条" in pc.user_prompt

    def test_simple_batch_template(self):
        builder = PromptBuilder()
        pc = builder.build_simple_prompt_batch(["弹幕一", "弹幕二", "弹幕三"])
        assert '"items"' in pc.user_prompt
        assert "【第3条】弹幕三" in pc.user_prompt
        assert "3 条弹幕" in pc.user_prompt


class TestAnalyzeBatch:

    def _make_client(self):
        client = LLMClient()
        client.enable_dual_path = True
        return client

    def test_per_item_alignment_dual_path(self):
        client = self._make_client()
        items = [_item(), _item(emotion="negative")]
        client.complex_client = _FakeAsyncClient([_complex_payload(items), _complex_payload(items)])
        client.simple_client = _FakeAsyncClient([_simple_payload(2)])
        complex_pc = PromptBuilder().build_complex_prompt_batch("音乐", [], [("a", None), ("b", None)])
        simple_pc = PromptBuilder().build_simple_prompt_batch(["a", "b"])
        results = asyncio.run(client.analyze_batch(complex_pc, simple_pc, 2))
        assert len(results) == 2
        # 两路完全一致 → 逐条 HIGH 共识
        assert all(r.consensus_level == ConsensusLevel.HIGH for r in results)
        assert all(r.jsd_score == pytest.approx(0.0) for r in results)
        # 句类来自简单路批量输出
        assert all(r.output.sentence_function.label == "assertion" for r in results)
        # 逐条情感标签按序对齐
        assert results[0].output.emotion.label == "positive"
        assert results[1].output.emotion.label == "negative"

    def test_count_mismatch_raises(self):
        client = self._make_client()
        client.complex_client = _FakeAsyncClient([
            _complex_payload([_item()]),  # 期望 2 条但只返回 1 条
            _complex_payload([_item(), _item()]),
        ])
        client.simple_client = _FakeAsyncClient([_simple_payload(2)])
        complex_pc = PromptBuilder().build_complex_prompt_batch("音乐", [], [("a", None), ("b", None)])
        simple_pc = PromptBuilder().build_simple_prompt_batch(["a", "b"])
        with pytest.raises(ValueError, match="条数不符"):
            asyncio.run(client.analyze_batch(complex_pc, simple_pc, 2))

    def test_single_path_batch(self):
        client = self._make_client()
        client.enable_dual_path = False
        client.complex_client = _FakeAsyncClient([_complex_payload([_item()])])
        client.simple_client = _FakeAsyncClient([_simple_payload(1)])
        complex_pc = PromptBuilder().build_complex_prompt_batch("音乐", [], [("a", None)])
        simple_pc = PromptBuilder().build_simple_prompt_batch(["a"])
        results = asyncio.run(client.analyze_batch(complex_pc, simple_pc, 1))
        assert len(results) == 1
        assert results[0].consensus_level == ConsensusLevel.HIGH


class TestSpeechActDimension:

    def test_prompt_contains_speech_act_labels(self):
        from danmaku_analyzer.prompt_builder import SPEECH_ACT_LABELS
        pc = PromptBuilder().build_complex_prompt("游戏", ["动作"], "帅")
        assert "speech_act" in pc.system_prompt
        for label in SPEECH_ACT_LABELS.split(" | "):
            assert label in pc.system_prompt
        batch = PromptBuilder().build_system_prompt_batch("游戏", ["动作"])
        assert "speech_act" in batch

    def test_speech_act_optional_on_response(self):
        from danmaku_analyzer.llm_models import LLMOutput
        base = {
            "emotion": {"label": "neutral", "confidence": 0.9},
            "cooperative_principle": {"violated": False, "maxim": None},
            "interaction_type": {"label": "other", "confidence": 0.9},
            "orthography": {"status": "standard", "confidence": 0.9},
        }
        assert LLMOutput.from_response(base).speech_act is None
        with_act = dict(base, speech_act={"label": "expressive", "confidence": 0.8})
        assert LLMOutput.from_response(with_act).speech_act.label == "expressive"

    def test_speech_act_zh_table_columns(self, tmp_path):
        from danmaku_analyzer.aggregator import AggregatedData
        from danmaku_analyzer.reporter import Reporter, _translate_column
        assert _translate_column("assertive") == "断言"
        assert _translate_column("commissive") == "承诺"
        reporter = Reporter(output_dir=str(tmp_path))
        item = AggregatedData(tname="游戏", zone_type="hot_zone")
        item.speech_act_distribution = {"assertive": 0.6, "expressive": 0.4}
        item.label_weight_sums["speech_act"] = 10.0
        item.valid_label_counts["speech_act"] = 10
        reports = reporter.generate_reports([item], metadata={"bvid": "BV1x"})
        assert os.path.exists(reports["speech_act"])
        assert os.path.exists(os.path.join(str(tmp_path), "言语行为分布表.csv"))
