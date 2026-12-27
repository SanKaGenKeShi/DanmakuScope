"""语料描述性统计 - 从去重语料表导出客观分布指标，不依赖 LLM"""

import csv
import io
import os
import re
import zipfile
from collections import Counter
from typing import Dict, List, Optional

import pandas as pd

from .report_schema import DEDUP_CORPUS_FILENAME, RAW_DANMAKU_FILENAME
from .utils.logger import get_logger

logger = get_logger(__name__)

HAN = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"\d")
SYMBOL = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9\s]")


def load_corpus(path: str, prefer_dedup: bool = True) -> pd.DataFrame:
    """读取 CSV 或报告 ZIP；ZIP 内优先去重语料表，回退原始弹幕表"""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            target = DEDUP_CORPUS_FILENAME if (prefer_dedup and DEDUP_CORPUS_FILENAME in names) else RAW_DANMAKU_FILENAME
            if target not in names:
                raise ValueError(f"报告 ZIP 缺少语料表: {path}")
            return pd.read_csv(io.BytesIO(zf.read(target)), encoding="utf-8-sig")
    return pd.read_csv(path, encoding="utf-8-sig")


class CorpusStats:
    def __init__(self, df: pd.DataFrame, top_n: int = 30):
        self.df = df
        self.top_n = top_n
        self.texts = [str(t) for t in df["content"].fillna("").tolist() if str(t).strip()]
        self.total = len(self.texts)

    def summary(self) -> pd.DataFrame:
        texts = self.texts
        n = self.total
        counter = Counter(texts)
        repeated = {k: v for k, v in counter.items() if v >= 2}
        short = [t for t in texts if 1 <= len(t.strip()) <= 4]
        no_punct = [t for t in texts if not SYMBOL.search(t)]
        pure_latin = [t for t in texts if LATIN.search(t) and not HAN.search(t) and not DIGIT.search(t)]
        pure_digit = [t for t in texts if DIGIT.search(t) and not HAN.search(t) and not LATIN.search(t)]
        pure_symbol = [t for t in texts if SYMBOL.search(t) and not HAN.search(t) and not LATIN.search(t) and not DIGIT.search(t)]
        mixed = [t for t in texts if HAN.search(t) and (LATIN.search(t) or DIGIT.search(t) or SYMBOL.search(t))]
        rows = [
            ("total_danmaku", n),
            ("unique_texts", len(counter)),
            ("repeated_text_types", len(repeated)),
            ("repeated_danmaku", sum(repeated.values())),
            ("repeated_rate", round(sum(repeated.values()) / n, 6) if n else 0.0),
            ("short_1_4_chars", len(short)),
            ("short_1_4_rate", round(len(short) / n, 6) if n else 0.0),
            ("no_punctuation", len(no_punct)),
            ("no_punctuation_rate", round(len(no_punct) / n, 6) if n else 0.0),
            ("pure_latin", len(pure_latin)),
            ("pure_digit", len(pure_digit)),
            ("pure_symbol", len(pure_symbol)),
            ("mixed_script", len(mixed)),
            ("mixed_script_rate", round(len(mixed) / n, 6) if n else 0.0),
            ("avg_length", round(sum(len(t.strip()) for t in texts) / n, 4) if n else 0.0),
        ]
        return pd.DataFrame(rows, columns=["metric", "value"])

    def top_texts(self) -> pd.DataFrame:
        counter = Counter(self.texts)
        rows = [{"content": text, "count": count, "rate": round(count / self.total, 6) if self.total else 0.0}
                for text, count in counter.most_common(self.top_n)]
        return pd.DataFrame(rows, columns=["content", "count", "rate"])

    def script_forms(self) -> pd.DataFrame:
        groups = {
            "pure_latin": lambda t: LATIN.search(t) and not HAN.search(t) and not DIGIT.search(t),
            "pure_digit": lambda t: DIGIT.search(t) and not HAN.search(t) and not LATIN.search(t),
            "pure_symbol": lambda t: SYMBOL.search(t) and not HAN.search(t) and not LATIN.search(t) and not DIGIT.search(t),
            "mixed_script": lambda t: HAN.search(t) and (LATIN.search(t) or DIGIT.search(t) or SYMBOL.search(t)),
        }
        rows = []
        for name, predicate in groups.items():
            hits = Counter(t for t in self.texts if predicate(t))
            for text, count in hits.most_common(self.top_n):
                rows.append({"form": name, "content": text, "count": count})
        return pd.DataFrame(rows, columns=["form", "content", "count"])

    def time_density(self) -> pd.DataFrame:
        if "time_sec" not in self.df.columns:
            return pd.DataFrame(columns=["time_sec", "count"])
        counts = Counter(int(float(t)) for t in self.df["time_sec"].fillna(0))
        rows = [{"time_sec": sec, "count": count} for sec, count in sorted(counts.items())]
        return pd.DataFrame(rows, columns=["time_sec", "count"])

    def export(self, out_dir: str, prefix: str = "corpus_stats") -> Dict[str, str]:
        os.makedirs(out_dir, exist_ok=True)
        tables = {
            "summary": self.summary(),
            "top_texts": self.top_texts(),
            "script_forms": self.script_forms(),
            "time_density": self.time_density(),
        }
        paths = {}
        for key, df in tables.items():
            path = os.path.join(out_dir, f"{prefix}_{key}.csv")
            df.to_csv(path, index=False, encoding="utf-8-sig")
            paths[key] = path
        logger.info(f"描述性统计已导出: {len(paths)} 张表 → {out_dir}")
        return paths
