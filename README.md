# DanmakuScope

B 站弹幕社会语言学分析工具（命令行 + 终端图形界面）。采集弹幕及视频元数据，经硬统计与 LLM 软标签双通道分析后，按官方分区（tname）聚合输出交叉统计表，为社会语言学/语料库语言学实证研究提供可溯源、可复核的语料数据。

当前版本：**v0.4.0-beta**

---

## 功能概述

| 能力 | 说明                                                                                              |
|------|---------------------------------------------------------------------------------------------------|
| 弹幕获取 | protobuf 分段接口（主路径）+ XML 兜底，支持 BV/AV/URL/番剧 EP 输入；默认抓取全部分 P 并合并，可选 `--split-pages` / `--page` / `--include-history` |
| 预处理 | 用户级去重、基于密度的时序动态切分（ruptures PELT）                                               |
| 硬统计 | 词类分布、词频表、音节结构、实词密度、正字法变体率（纯正则）                                         |
| LLM 软标签 | 情感、合作原则、互动类型、句类、言语行为、正字法状态（双路推理 + JSD 共识）                          |
| 统计推断 | Wilson 置信区间 + 样本量校验，可选单视频段间 Mann-Whitney U（默认关闭）                   |
| 分析报告 | 可选调用 LLM 生成社会语言学语料分析报告                                                           |
| 描述性统计 | `stats` 命令：从去重语料 CSV 或报告 ZIP 导出汇总、高频文本、书写形式与时间密度表                       |
| 产出打包 | 全部产出自动打包为 `[BV号]视频标题.zip`                                                           |
| 语料库比较 | 跨视频复数分析：同分区自动合并分析（冷热区配对/跨时段历时检验），跨分区比对（KW/Mann-Whitney U/Cliff's delta）+ 分区缺口补足建议 + R/Python 双后端可视化 |
| 学术产出 | 方法论描述自动生成（单视频 methodology.md / 语料库级 corpus_methodology.md）+ LaTeX 表格片段 / APA 统计文本导出（推断文本覆盖 KW/逐对 MWU/配对 Wilcoxon/note 注记，含检验轴措辞） |
| 规模化与可复现 | 任务队列调度（中断无损恢复）+ 语料库快照 diff + YAML 批量脚本 + 可复现 manifest |
| TUI 界面 | Textual 终端图形界面：个体分析/复数分析双模式、首启向导、设置中心（基础/专家分档，含参数说明与 LLM 连接检测）、设置持久化 |

---

## 数据流

```
输入解析 → 爬取（带缓存）→ 社会变量构造 → 用户去重 → 时序切分
    → 硬统计 + LLM 分析（并发池）→ 聚合 → 统计验证 → 报告生成 → ZIP 打包
```

---

## 安装

**前置要求**：Python ≥ 3.10，兼容 OpenAI API 格式的 LLM 端点。

```bash
git clone https://github.com/SanKaGenKeShi/DanmakuScope.git
cd DanmakuScope
pip install .
# 开发环境：pip install -e ".[dev]"
```

或使用 [uv](https://docs.astral.sh/uv/)（仓库附带 `uv.lock` 锁文件，依赖可复现）：

```bash
uv sync                 # 运行环境（含项目本体）
uv sync --extra dev     # 开发环境（pytest/ruff 等）
uv sync --extra viz     # 含 Python 可视化依赖（matplotlib/seaborn）
```

---

## 配置

```bash
cd danmaku_analyzer
cp .env.example .env
```

**必填项**（LLM 双轨配置）：

| 变量 | 说明 |
|------|------|
| `COMPLEX_LLM_BASE_URL` | 复杂任务（情感/合作原则/互动/正字法）API 地址 |
| `COMPLEX_LLM_API_KEY` | 对应 API Key |
| `COMPLEX_LLM_MODEL` | 模型标识 |
| `SIMPLE_LLM_BASE_URL` | 简单任务（句类）API 地址 |
| `SIMPLE_LLM_API_KEY` | 对应 API Key |
| `SIMPLE_LLM_MODEL` | 模型标识 |

**关键可选项**（完整列表见 `.env.example`）：

| 变量 | 说明 |
|------|------|
| `ENABLE_LLM_ANALYSIS_REPORT` | 启用 LLM 社会语言学分析报告生成（默认开启，需配置分析报告 LLM） |
| `ANALYSIS_REPORT_LLM_BASE_URL` / `_API_KEY` / `_MODEL` | 分析报告 LLM，独立配置（不再自动复用复杂任务 LLM） |
| `DATA_ROOT` | 数据输出根目录，默认 `~/.danmaku-scope` |
| `SIMPLE_LLM_ENABLE_THINKING` / `COMPLEX_LLM_ENABLE_THINKING` / `ANALYSIS_REPORT_LLM_ENABLE_THINKING` | 三个 LLM 各自独立的思考模式开关（默认全部关闭） |

**B 站登录凭证**（推荐扫码登录，无需手动配置）：

```bash
danmaku-analyzer login      # 终端显示二维码，手机扫码后凭证自动保存
danmaku-analyzer account    # 验证凭证有效性
```

凭证保存至 `DATA_ROOT/credential.json`，`analyze`/`batch` 自动加载（优先级：`--credential` 文件 → 登录凭证 → `.env` 中的 `BILIBILI_SESSDATA`）。无有效凭证时仅能获取极少量弹幕。

---

## 使用

```bash
# 单视频分析
danmaku-analyzer analyze BV1xx411c7mD

# 指定输出目录
danmaku-analyzer analyze BV1xx411c7mD -o ./output

# 批量分析
danmaku-analyzer batch BV1xx411c7mD BV1yy411c7mE

# 频次排序采样（默认取每段前 N 条）
danmaku-analyzer analyze BV1xx411c7mD --freq-based --top-n 15

# 跳过缓存强制重新爬取
danmaku-analyzer analyze BV1xx411c7mD --no-cache

# 多 P：默认合并为一份语料；分 P 独立分析 / 仅指定分 P / 补齐历史弹幕
danmaku-analyzer analyze BV1xx411c7mD --split-pages
danmaku-analyzer analyze BV1xx411c7mD --page 2
danmaku-analyzer analyze BV1xx411c7mD --include-history

# 语料描述性统计（默认优先读取去重语料表）
danmaku-analyzer stats "[BV1xx]标题.zip" -o ./stats

# 版本信息 / 当前配置
danmaku-analyzer version
danmaku-analyzer config

# 扫码登录 / 凭证状态
danmaku-analyzer login
danmaku-analyzer account

# 跨视频复数分析（同分区自动合并分析，跨分区比对；逐个分析 + 语料库聚合 + 推断统计，复用已有报告）
danmaku-analyzer plural BV1xx411c7mD BV1yy411c7mE

# 全部重新分析，不复用过往数据
danmaku-analyzer plural BV1xx411c7mD --no-reuse

# 断点续传：从进度文件跳过已完成视频
danmaku-analyzer plural BV1xx411c7mD BV1yy411c7mE --resume

# 语料库级聚合（回读单视频 ZIP，可选 --from-index 从索引聚合 / --with-plots 生成可视化脚本）
danmaku-analyzer corpus "[BV1xx]标题.zip" "[BV1yy]标题.zip" --with-plots

# 多格式导出（报告 ZIP 或聚合 CSV → LaTeX 表格片段 / APA 统计文本）
danmaku-analyzer export "[BV1xx]标题.zip" --format latex
danmaku-analyzer export "[corpus]_3videos_xxx.zip" --format apa

# 语料库快照对比（视频级新增/移除/变更，支撑历时研究）
danmaku-analyzer diff "[corpus]_3videos_旧.zip" "[corpus]_5videos_新.zip"

# 批量脚本模式（YAML 任务文件定义 analyze/batch/plural 任务集）
danmaku-analyzer script tasks.yaml

# 语料库补足建议（分区缺口 + 在线候选视频；--gaps-only 仅离线缺口）
danmaku-analyzer suggest 游戏 音乐 --per-partition 5
danmaku-analyzer suggest --gaps-only
```

**TUI 界面**（个体分析 / 复数分析双模式，首次启动弹出配置向导，设置中心基础/专家分档并支持参数编辑与持久化）：

```bash
danmaku-tui
```

---

## 产出结构

每次分析生成一个 ZIP 包：

```
[BV号]视频标题.zip
├── table_lexical_by_partition.csv      # 词类占比 × 分区
├── table_orthography.csv               # 正字法统计
├── table_sentence_function.csv         # 句类分布
├── table_speech_act.csv                # 言语行为分布
├── danmaku_dedup.csv                   # 按用户去重的清洗语料
├── word_frequency.csv                  # 词频表
├── table_emotion.csv                   # 情感分布
├── table_interaction_type.csv          # 互动类型分布
├── table_consensus_stats.csv           # 共识水平统计
├── danmaku_raw.csv                     # 全量原始弹幕（Unicode NFC 归一，未过滤去重，供语料附录与复核）
├── report.html                         # HTML 可视化报告（离线单文件，双击直读）
├── heatmap_data.json                   # 热力图数据
├── kappa_ready.csv                     # 编码员间一致性复核用
├── metadata.json                       # 元数据（含双路 Kappa 质控指标）
├── methodology.md                      # 方法论描述（可直接引用）
├── repro_manifest.json                 # 可复现环境快照（依赖版本/白名单配置，无敏感字段）
├── sociolinguistic_analysis_report.md  # LLM 分析报告（可选）
└── 词类统计表.csv 等 8 份中文版          # 7 份聚合表 + 原始弹幕表的中文列头版，仅供阅读
```

英文版保持契约名供程序回读（语料库聚合/导出消费英文版）；中文版为同名双产出，解压工具对中文名支持异常时不影响英文版完整性。

### 兼容与结果解释（v0.4.0-beta）

- **统计分母**：词级指标按总词数、每千字指标按总字符数、弹幕级指标按条数合并；软标签比例按该维度的有效标注权重和计算。CSV 新增分母及有效标注数列，`metadata.json` 以 `statistics_schema_version=2.0` 标记统计契约。
- **缺失与零频**：有效观测中未出现的类别记为 `0`；缺表或无有效标注分母时保留空值（程序回读为 `NaN`），表示未知，不解释为中性、规范书写或零发生率。软标签描述所选非随机样本，不直接代表整视频总体。
- **分析状态**：`analysis_status` 区分 `ok`、`degraded`（部分请求失败）和 `failed`（无有效标签）。失败记录仍以权重 `0.2` 保留供复核，未知维度不进入标签分布；全部标签失败时保留原始弹幕与硬统计档案，CLI/TUI 明示失败。
- **档案保护**：每次视频分析使用独立中间目录，ZIP 经全成员 CRC、必需文件及 BV 号校验后原子归档；打包失败保留源文件，失败分析不会覆盖已有成功 ZIP。`--resume` 与报告复用只接受完整且非失败的档案。
- **语料库比较**：`CORPUS_ZONE_POLICY=all` 时冷热区分别检验，每项指标按有效唯一视频数检查门槛；单分区冷热区配对检验保留，所有 p 值仍未作多重比较校正。可视化分布图直接使用同包 `corpus_summary.csv`。
- **旧报告兼容**：旧 ZIP 缺少分母时会告警并使用弹幕数作兼容估计；升级或重新聚合不能自动修正旧统计。需要新口径结果时重新分析源视频（复数分析使用 `--no-reuse`，不同时使用 `--resume`）。`PROMPT_VERSION` 为 `v2.4.0`（新增言语行为维度）；Prompt 版本相同不代表新旧统计口径相同。
- **文本归一化（v0.4.0-beta）**：弹幕内容统一执行 Unicode NFC 归一（含换行统一与控制字符去除），保障分词与硬统计可复现，`danmaku_raw.csv` 存归一后文本；爬虫缓存 schema 升至 v3，升级后旧缓存一次性失效并按新口径重拉。

---

## 目录结构

```
danmaku_analyzer/
├── cli.py                  # CLI 入口（click + rich）
├── pipeline.py             # 流程编排（阶段式）
├── config.py               # 业务配置中心（pydantic-settings）
├── llm_config.py           # LLM 配置中心
├── account.py              # B 站二维码登录与凭证管理（三级回退收口）
├── errors.py               # 异常层次（DanmakuScopeError 基类 + 边界错误）
├── partitions.py           # 分区映射单一数据源（TID↔分区名）
├── crawler.py              # B 站爬虫（protobuf + XML 兜底）
├── social_variables.py     # 社会变量锚定（tname + tags）
├── user_deduplicator.py    # 用户级去重
├── timeline_segmenter.py   # 时序切分（PELT / 等分）
├── hard_metrics.py         # 硬统计（词类/密度/正字法正则）
├── context_provider.py     # 微语境构建
├── prompt_builder.py       # Prompt 组装（社会语境注入）
├── llm_models.py           # LLM 输出数据模型（Pydantic）
├── llm_consensus.py        # 共识算法纯函数（JSD/合并/权重）
├── llm_client.py           # 双路推理编排（API 调用层）
├── llm_factory.py          # 统一 LLM 客户端工厂
├── report_generator.py     # LLM 分析报告生成器
├── aggregator.py           # 嵌套聚合（分区/热区）
├── statistical_validator.py # 统计推断（Wilson CI + 语料库级 KW/MWU/Cliff's delta）
├── reporter.py             # 报告文件导出
├── report_archive.py       # 单视频隔离目录、完整性校验与原子归档
├── report_schema.py        # 报告表名与指标列单一数据源（文件名/列组/统计列）
├── methodology.py          # 方法论描述生成（methodology.md）
├── exporter.py             # 多格式导出（LaTeX/APA）
├── corpus_stats.py         # 语料描述性统计（客观规则指标）
├── reproducibility.py      # 可复现 manifest（运行环境快照）
├── cache_manager.py        # 缓存管理（Pickle, 12h TTL）
├── corpus_store.py         # 语料库索引（corpus_index.json）
├── corpus_builder.py       # 语料库级聚合（ZIP 回读 + 跨视频比较表 + manifest 校验）
├── corpus_suggester.py     # 语料库补足建议（缺口分析 + 候选推荐）
├── corpus_visualizer.py    # 可视化脚本模板（R/ggplot2 与 matplotlib/seaborn 双后端）
├── scheduler/              # 任务调度子包（asyncio.Queue + 状态持久化，中断无损恢复）
├── tui/                    # TUI 子包（Textual：主应用/文案与偏好/设置中心）
├── utils/                  # 工具子包（日志/解析器/Token 计数/文本归一化）
└── lexicon/                # 自定义词典 + 报告规范
tests/
├── test_statistics.py      # 语料库级推断统计（KW/MWU/Cliff's delta + corpus_compare）
└── test_temporal.py        # 历时维度分桶（ENABLE_TEMPORAL_GROUPING + 统计分层）
```

---

## 技术栈

- **CLI**：click, rich
- **TUI**：textual
- **配置**：pydantic-settings
- **硬统计**：jieba（自定义词典）, regex, emoji
- **语义分析**：openai SDK, tenacity, tiktoken
- **统计**：scipy, numpy, ruptures
- **爬虫**：bilibili-api-python, httpx, qrcode（扫码登录）
- **数据处理**：pandas
- **任务文件**：pyyaml（批量脚本模式）
- **可视化**（可选 viz 组）：matplotlib, seaborn
- **日志**：loguru
- **测试**：pytest

---

## 测试

```bash
pytest
```

---

## License

GPL-3.0
