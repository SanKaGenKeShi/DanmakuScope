"""语料描述性统计命令与计算测试"""

import os
import zipfile

import pandas as pd

from click.testing import CliRunner

from danmaku_analyzer.cli import cli
from danmaku_analyzer.corpus_stats import CorpusStats, load_corpus
from danmaku_analyzer.report_schema import DEDUP_CORPUS_FILENAME, RAW_DANMAKU_FILENAME


def _write_zip(path, dedup_texts, raw_texts):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(DEDUP_CORPUS_FILENAME, pd.DataFrame({"content": dedup_texts, "time_sec": range(len(dedup_texts))}).to_csv(index=False))
        zf.writestr(RAW_DANMAKU_FILENAME, pd.DataFrame({"content": raw_texts, "time_sec": range(len(raw_texts))}).to_csv(index=False))


def test_load_corpus_prefers_dedup_and_can_use_raw(tmp_path):
    zip_path = tmp_path / "report.zip"
    _write_zip(zip_path, ["去重语料", "补充", "收尾"], ["原始弹幕", "原始弹幕"])
    assert load_corpus(str(zip_path))["content"].tolist() == ["去重语料", "补充", "收尾"]
    assert load_corpus(str(zip_path), prefer_dedup=False)["content"].tolist() == ["原始弹幕", "原始弹幕"]


def test_corpus_stats_metrics(tmp_path):
    df = pd.DataFrame({"content": ["好好好", "好好好", "nb", "666", "前方高能！"], "time_sec": [1, 1, 2, 2, 3]})
    stats = CorpusStats(df, top_n=3)
    summary = dict(zip(stats.summary()["metric"], stats.summary()["value"]))
    assert summary["total_danmaku"] == 5
    assert summary["unique_texts"] == 4
    assert summary["repeated_danmaku"] == 2
    assert summary["short_1_4_chars"] == 4
    assert summary["pure_digit"] == 1
    assert summary["pure_latin"] == 1
    assert summary["mixed_script"] == 1
    paths = stats.export(str(tmp_path))
    assert set(paths) == {"summary", "top_texts", "script_forms", "time_density"}
    assert pd.read_csv(paths["top_texts"], encoding="utf-8-sig")["content"].iloc[0] == "好好好"
    assert pd.read_csv(paths["time_density"], encoding="utf-8-sig")["count"].tolist() == [2, 2, 1]


def test_stats_cli(tmp_path):
    csv_path = tmp_path / "corpus.csv"
    pd.DataFrame({"content": ["好好好", "nb", "666"], "time_sec": [1, 2, 3]}).to_csv(csv_path, index=False)
    out_dir = tmp_path / "out"
    result = CliRunner().invoke(cli, ["stats", str(csv_path), "-o", str(out_dir), "--top-n", "2"])
    assert result.exit_code == 0
    assert os.path.exists(out_dir / "corpus_stats_summary.csv")
    assert len(pd.read_csv(out_dir / "corpus_stats_top_texts.csv", encoding="utf-8-sig")) == 2


def test_corpus_stats_empty_and_missing_time(tmp_path):
    empty = CorpusStats(pd.DataFrame({"content": []}), top_n=5)
    summary = dict(zip(empty.summary()["metric"], empty.summary()["value"]))
    assert summary["total_danmaku"] == 0
    assert summary["repeated_rate"] == 0.0
    assert empty.time_density().empty

    no_time = CorpusStats(pd.DataFrame({"content": ["abc", "abc", "666"]}), top_n=2)
    assert no_time.time_density().empty
    assert dict(zip(no_time.summary()["metric"], no_time.summary()["value"]))["repeated_danmaku"] == 2
