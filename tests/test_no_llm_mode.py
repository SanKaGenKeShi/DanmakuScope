"""跳过 LLM 标注（ENABLE_LLM_LABELING=False / --no-llm）测试

验证：不发起任何 LLM 调用、ZIP 完整性校验通过、语料与硬统计完整落盘、
标注维度表保留但为空、分析状态标记为 skipped 而非 failed。
"""

import asyncio
import csv
import io
import json
import zipfile
from types import SimpleNamespace

import pytest

import danmaku_analyzer.llm_client as llm_module
import danmaku_analyzer.pipeline as pipeline
from danmaku_analyzer.hard_metrics import HardMetricsResult
from danmaku_analyzer.report_archive import ReportArchive
from danmaku_analyzer.report_schema import (
    DEDUP_CORPUS_FILENAME,
    KAPPA_READY_FILENAME,
    RAW_DANMAKU_FILENAME,
    SEGMENTS_FILENAME,
    TABLE_EMOTION,
    TABLE_LEXICAL,
)

BVID = "BV1xx411c7mD"


@pytest.fixture
def no_llm_pipeline(monkeypatch, tmp_path):
    """离线管线：任何 LLM 调用都直接判为失败，用以证明跳过路径确实不触达 LLM"""

    llm_calls = []

    class OfflineHardMetrics:
        async def analyze_async(self, texts):
            return HardMetricsResult(
                pos_distribution={"n": 0.5, "v": 0.5}, syllable_distribution={"单音节": 1.0},
                avg_word_length=2.0, content_word_density=0.6, punctuation_emoji_rate=0.25,
                orthography_hard_metrics={"uppercase_abbr_per_1000": 1.0},
                total_danmaku_count=len(texts), total_word_count=len(texts),
                total_char_count=len(texts) * 2,
            )

    class OfflineContext:
        def get_context(self, danmaku, segment, segment_danmaku):
            return SimpleNamespace(to_prompt_text=lambda: danmaku.content)

    async def forbidden_analyze(self, *args, **kwargs):
        llm_calls.append("analyze")
        raise AssertionError("跳过 LLM 标注时不应发起单条调用")

    async def forbidden_batch(self, *args, **kwargs):
        llm_calls.append("analyze_batch")
        raise AssertionError("跳过 LLM 标注时不应发起批量调用")

    monkeypatch.setattr(llm_module, "complex_backend", lambda **kwargs: object())
    monkeypatch.setattr(llm_module, "simple_backend", lambda **kwargs: object())
    monkeypatch.setattr(pipeline.LLMClient, "analyze", forbidden_analyze)
    monkeypatch.setattr(pipeline.LLMClient, "analyze_batch", forbidden_batch)
    monkeypatch.setattr(pipeline, "HardMetricsAnalyzer", OfflineHardMetrics)
    monkeypatch.setattr(pipeline, "ContextProvider", OfflineContext)

    async def crawl(bvid, options):
        from danmaku_analyzer.crawler import DanmakuItem, VideoMeta

        items = [
            DanmakuItem(uid_hash=f"{bvid}-u{i}", content=f"弹幕内容{i}", time_sec=float(i), identity_type="real_user")
            for i in range(8)
        ]
        items.append(
            DanmakuItem(uid_hash=f"{bvid}-u0", content="重复弹幕", time_sec=8.0, identity_type="real_user")
        )
        meta = VideoMeta(
            bvid=bvid, title=f"标题-{bvid}", tname="游戏", tags=["测试"],
            pubdate=__import__("datetime").datetime(2025, 1, 1), cid=1,
        )
        return pipeline.CrawlOutput(meta=meta, danmaku_list=items)

    monkeypatch.setattr(pipeline, "_stage_crawl", crawl)
    return SimpleNamespace(tmp_path=tmp_path, calls=llm_calls)


def _run(no_llm_pipeline, **kwargs):
    return asyncio.run(pipeline.analyze_video(
        BVID,
        output_dir=str(no_llm_pipeline.tmp_path),
        no_llm=True,
        progress_callback=lambda *args: None,
        **kwargs,
    ))


def test_no_llm_skips_all_llm_calls(no_llm_pipeline):
    result = _run(no_llm_pipeline)
    assert no_llm_pipeline.calls == []
    assert result.analysis_status == "skipped"
    assert result.zip_valid


def test_no_llm_archive_passes_integrity_and_marks_skipped(no_llm_pipeline):
    result = _run(no_llm_pipeline)
    assert ReportArchive(result.zip_path, BVID).validate()
    with zipfile.ZipFile(result.zip_path) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        assert metadata["analysis_status"] == "skipped"
        assert metadata["llm_labeling_enabled"] is False
        assert metadata["analysis_sample_count"] == 0
        assert metadata["failed_sample_count"] == 0
        assert KAPPA_READY_FILENAME not in archive.namelist()


def test_no_llm_keeps_raw_and_dedup_corpus(no_llm_pipeline):
    result = _run(no_llm_pipeline)
    with zipfile.ZipFile(result.zip_path) as archive:
        names = archive.namelist()
        assert RAW_DANMAKU_FILENAME in names
        assert DEDUP_CORPUS_FILENAME in names
        assert SEGMENTS_FILENAME in names
        raw = list(csv.DictReader(io.StringIO(archive.read(RAW_DANMAKU_FILENAME).decode("utf-8-sig"))))
        dedup = list(csv.DictReader(io.StringIO(archive.read(DEDUP_CORPUS_FILENAME).decode("utf-8-sig"))))
        segments = list(csv.DictReader(io.StringIO(archive.read(SEGMENTS_FILENAME).decode("utf-8-sig"))))
        assert len(raw) >= len(dedup) > 0
        assert segments and all(row["segment_id"] != "" for row in segments)
        # 去重语料的每条都能定位到分段
        assert all(row["segment_id"] != "" for row in dedup)


def test_no_llm_keeps_hard_metrics_and_empty_label_tables(no_llm_pipeline):
    result = _run(no_llm_pipeline)
    with zipfile.ZipFile(result.zip_path) as archive:
        lexical = list(csv.DictReader(io.StringIO(archive.read(TABLE_LEXICAL).decode("utf-8-sig"))))
        assert lexical and float(lexical[0]["avg_word_length"]) == pytest.approx(2.0)
        assert int(lexical[0]["danmaku_count"]) > 0
        # 标注维度表仍需存在（归档核心文件），但不应伪造任何标签
        emotion = list(csv.DictReader(io.StringIO(archive.read(TABLE_EMOTION).decode("utf-8-sig"))))
        assert all(float(row.get("label_weight_sum") or 0) == 0 for row in emotion)


def test_no_llm_flag_off_still_calls_llm(no_llm_pipeline):
    """默认（no_llm=False）必须照常触达 LLM，证明开关不会静默改变既有行为"""
    result = asyncio.run(pipeline.analyze_video(
        BVID,
        output_dir=str(no_llm_pipeline.tmp_path),
        progress_callback=lambda *args: None,
    ))
    assert no_llm_pipeline.calls
    assert result.analysis_status == "failed"
