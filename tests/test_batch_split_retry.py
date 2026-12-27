"""段内批量二分重试测试 - 条数不符时先拆半，拆到单条才逐条兜底"""

import asyncio
import datetime
from types import SimpleNamespace

import pytest

import danmaku_analyzer.llm_client as llm_module
import danmaku_analyzer.pipeline as pipeline
from danmaku_analyzer.hard_metrics import HardMetricsResult
from danmaku_analyzer.llm_models import ConsensusLevel, DualPathResult, LLMOutput
from danmaku_analyzer.pipeline import PreprocessOutput
from danmaku_analyzer.social_variables import SocialVariables
from danmaku_analyzer.timeline_segmenter import TimeSegment
from danmaku_analyzer.user_deduplicator import DeduplicationResult


def _make_pre(texts):
    from danmaku_analyzer.crawler import DanmakuItem

    danmaku = [
        DanmakuItem(uid_hash=f"u{i}", content=text, time_sec=float(i), identity_type="real_user")
        for i, text in enumerate(texts)
    ]
    segment = TimeSegment(
        start_time=0.0, end_time=float(len(texts) - 1),
        danmaku_indices=list(range(len(texts))), density=1.0, zone_type="hot_zone",
    )
    return PreprocessOutput(
        social_vars=SocialVariables(tname="游戏", tags=["测试"]),
        dedup_result=DeduplicationResult(
            deduplicated_danmaku=danmaku, total_count=len(danmaku),
            unique_real_user_count=len(danmaku), unknown_device_count=0, duplicate_count=0,
        ),
        segments=[segment],
    )


@pytest.fixture
def batch_pipeline(monkeypatch):
    """离线管线：屏蔽真实后端与重型依赖，仅保留批量调度逻辑"""

    class OfflineHardMetrics:
        async def analyze_async(self, texts):
            return HardMetricsResult(
                pos_distribution={"n": 1.0}, syllable_distribution={"single": 1.0},
                avg_word_length=2.0, content_word_density=1.0, punctuation_emoji_rate=0.0,
                orthography_hard_metrics={"uppercase_abbr_per_1000": 0.0},
                total_danmaku_count=len(texts), total_word_count=len(texts),
                total_char_count=len(texts) * 2,
            )

    class OfflineContext:
        def get_context(self, danmaku, segment, segment_danmaku):
            return SimpleNamespace(to_prompt_text=lambda: danmaku.content)

    def fake_result(prompt_version="offline-test"):
        return DualPathResult(
            LLMOutput.default(), ConsensusLevel.HIGH, 0.0, 1.0, [{}], prompt_version,
        )

    monkeypatch.setattr(llm_module, "complex_backend", lambda **kwargs: object())
    monkeypatch.setattr(llm_module, "simple_backend", lambda **kwargs: object())
    monkeypatch.setattr(pipeline, "HardMetricsAnalyzer", OfflineHardMetrics)
    monkeypatch.setattr(pipeline, "ContextProvider", OfflineContext)
    return SimpleNamespace(module=pipeline, result=fake_result)


def _options(monkeypatch):
    """局部选项：批量开关只作用于本次调用，不污染全局配置单例"""
    options = pipeline.PipelineOptions(input_str="BV1test")
    monkeypatch.setattr(options.settings, "ENABLE_BATCH_SEGMENT_ANALYSIS", True)
    return options


def test_batch_split_retry_restores_all_items(monkeypatch, batch_pipeline):
    """整批条数不符时拆半重试，半数可成功，记录数与顺序完整且不触发逐条回退"""
    texts = [f"sample-{i}" for i in range(8)]
    pre = _make_pre(texts)
    batch_calls = []
    single_calls = []

    async def fake_batch(self, complex_prompt, simple_prompt, expected_count):
        batch_calls.append(expected_count)
        if expected_count > 4:
            raise ValueError(f"批量输出条数不符: 期望 {expected_count}，实际 {expected_count - 1}")
        return [batch_pipeline.result() for _ in range(expected_count)]

    async def fake_analyze(self, complex_prompt, simple_prompt):
        single_calls.append(1)
        return batch_pipeline.result()

    monkeypatch.setattr(pipeline.LLMClient, "analyze_batch", fake_batch)
    monkeypatch.setattr(pipeline.LLMClient, "analyze", fake_analyze)

    analysis = asyncio.run(pipeline._stage_analyze_segments(pre, _options(monkeypatch)))

    assert batch_calls == [8, 4, 4]
    assert single_calls == []
    assert [d.content for d in analysis.sample_danmaku] == texts
    assert [record.segment_id for record in analysis.records] == [0] * len(texts)


def test_batch_split_retry_falls_back_to_single_at_unit(monkeypatch, batch_pipeline):
    """拆到单条仍失败才逐条兜底，且不丢失任何样本"""
    texts = [f"sample-{i}" for i in range(4)]
    pre = _make_pre(texts)
    batch_calls = []
    single_calls = []

    async def fake_batch(self, complex_prompt, simple_prompt, expected_count):
        batch_calls.append(expected_count)
        raise ValueError("批量输出条数不符")

    async def fake_analyze(self, complex_prompt, simple_prompt):
        single_calls.append(1)
        return batch_pipeline.result()

    monkeypatch.setattr(pipeline.LLMClient, "analyze_batch", fake_batch)
    monkeypatch.setattr(pipeline.LLMClient, "analyze", fake_analyze)

    analysis = asyncio.run(pipeline._stage_analyze_segments(pre, _options(monkeypatch)))

    assert batch_calls == [4, 2, 2, 1, 1, 1, 1]
    assert len(single_calls) == 4
    assert [d.content for d in analysis.sample_danmaku] == texts
    assert len(analysis.records) == len(texts)


def test_batch_success_does_not_split(monkeypatch, batch_pipeline):
    """整批成功时不应触发任何拆半或逐条回退"""
    texts = [f"sample-{i}" for i in range(5)]
    pre = _make_pre(texts)
    batch_calls = []

    async def fake_batch(self, complex_prompt, simple_prompt, expected_count):
        batch_calls.append(expected_count)
        return [batch_pipeline.result() for _ in range(expected_count)]

    async def fake_analyze(self, complex_prompt, simple_prompt):
        raise AssertionError("整批成功时不应逐条调用")

    monkeypatch.setattr(pipeline.LLMClient, "analyze_batch", fake_batch)
    monkeypatch.setattr(pipeline.LLMClient, "analyze", fake_analyze)

    analysis = asyncio.run(pipeline._stage_analyze_segments(pre, _options(monkeypatch)))

    assert batch_calls == [5]
    assert len(analysis.records) == len(texts)
