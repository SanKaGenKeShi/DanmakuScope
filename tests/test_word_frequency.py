"""词频表产出测试 - 收录口径、段级去重与频次排序"""

import asyncio
import csv
import io
import zipfile
from datetime import datetime
from types import SimpleNamespace

import pytest

import danmaku_analyzer.llm_client as llm_module
import danmaku_analyzer.pipeline as pipeline
from danmaku_analyzer.hard_metrics import HardMetricsAnalyzer, HardMetricsResult
from danmaku_analyzer.report_schema import WORD_FREQUENCY_FILENAME

BVID = "BV1xx411c7mD"


def _metrics(words):
    return HardMetricsResult(
        pos_distribution={}, syllable_distribution={}, avg_word_length=1.0,
        content_word_density=1.0, punctuation_emoji_rate=0.0,
        orthography_hard_metrics={}, total_danmaku_count=1,
        total_word_count=sum(c for _, _, c in words), total_char_count=1,
        word_frequencies=words,
    )


class TestIndexableWord:
    """收录口径：标点与非文字条目不得进入词表"""

    @pytest.mark.parametrize("word,pos", [("，", "x"), ("？", "x"), ("！", "x"), ("。", "x"), ("…", "w")])
    def test_punctuation_excluded(self, word, pos):
        from danmaku_analyzer.hard_metrics import _is_indexable_word
        assert not _is_indexable_word(word, pos)

    @pytest.mark.parametrize("word,pos", [("示例名", "n"), ("示例词", "n"), ("yyds", "nz"), ("666", "m")])
    def test_words_included(self, word, pos):
        from danmaku_analyzer.hard_metrics import _is_indexable_word
        assert _is_indexable_word(word, pos)

    def test_punctuation_still_counts_in_hard_metrics(self):
        """过滤只作用于词表，硬统计口径不变"""
        result = HardMetricsAnalyzer().analyze(["好，太好了！"])
        assert result.total_word_count > 0
        assert all(w not in {"，", "！"} for w, _, _ in result.word_frequencies)


@pytest.fixture
def freq_pipeline(monkeypatch, tmp_path):
    class OfflineHardMetrics:
        async def analyze_async(self, texts):
            return _metrics([("示例名", "n", 3), ("示例词", "n", 2), ("示例人", "nr", 1)])

    class OfflineContext:
        def get_context(self, danmaku, segment, segment_danmaku):
            return SimpleNamespace(to_prompt_text=lambda: danmaku.content)

    async def crawl(bvid, options):
        from danmaku_analyzer.crawler import DanmakuItem, VideoMeta
        items = [
            DanmakuItem(uid_hash=f"u{i}", content=f"内容{i}", time_sec=float(i), identity_type="real_user")
            for i in range(6)
        ]
        return pipeline.CrawlOutput(
            meta=VideoMeta(bvid=bvid, title="t", tname="游戏", tags=["x"],
                           pubdate=datetime(2025, 1, 1), cid=1),
            danmaku_list=items,
        )

    monkeypatch.setattr(llm_module, "complex_backend", lambda **kwargs: object())
    monkeypatch.setattr(llm_module, "simple_backend", lambda **kwargs: object())
    monkeypatch.setattr(pipeline, "HardMetricsAnalyzer", OfflineHardMetrics)
    monkeypatch.setattr(pipeline, "ContextProvider", OfflineContext)
    monkeypatch.setattr(pipeline, "_stage_crawl", crawl)
    return tmp_path


def test_word_frequency_written_into_archive(freq_pipeline):
    result = asyncio.run(pipeline.analyze_video(
        BVID, output_dir=str(freq_pipeline), no_llm=True, progress_callback=lambda *a: None,
    ))
    assert result.zip_valid
    with zipfile.ZipFile(result.zip_path) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read(WORD_FREQUENCY_FILENAME).decode("utf-8-sig"))))
    assert {row["word"] for row in rows} == {"示例名", "示例词", "示例人"}
    by_word = {row["word"]: int(row["frequency"]) for row in rows}
    # 单段单份硬统计，词频与替身返回次数一致（不得因记录数放大）
    assert by_word["示例名"] == 3 and by_word["示例词"] == 2 and by_word["示例人"] == 1


def test_word_frequency_sorted_by_frequency(freq_pipeline):
    result = asyncio.run(pipeline.analyze_video(
        BVID, output_dir=str(freq_pipeline), no_llm=True, progress_callback=lambda *a: None,
    ))
    with zipfile.ZipFile(result.zip_path) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read(WORD_FREQUENCY_FILENAME).decode("utf-8-sig"))))
    freqs = [int(row["frequency"]) for row in rows]
    assert freqs == sorted(freqs, reverse=True)
    assert all(float(row["per_10k"]) >= 0 for row in rows)


def test_segment_dedup_does_not_multiply(freq_pipeline):
    """同一段的硬统计只有一份，词频不得因该段存在多条记录而翻倍"""
    result = asyncio.run(pipeline.analyze_video(
        BVID, output_dir=str(freq_pipeline), no_llm=True, progress_callback=lambda *a: None,
    ))
    with zipfile.ZipFile(result.zip_path) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read(WORD_FREQUENCY_FILENAME).decode("utf-8-sig"))))
    by_word = {row["word"]: int(row["frequency"]) for row in rows}
    assert by_word["示例名"] == 3
    assert sum(by_word.values()) == 6
