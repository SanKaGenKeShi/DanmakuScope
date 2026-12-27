"""
CLI 入口模块 - 命令行界面
"""

import asyncio
import os
import sys
from typing import Dict, List, Optional

import click
from rich.console import Console
from rich.table import Table

from .config import get_settings
from .errors import InputParseError
from .llm_config import get_llm_settings
from .prefs import apply_saved_prefs
from .utils.logger import get_logger, setup_logger
from . import __version__

logger = get_logger(__name__)
console = Console()


@click.group()
@click.option('--debug', is_flag=True, help='启用调试模式')
@click.option('--log-level', default='INFO', help='日志级别')
def cli(debug: bool, log_level: str):
    """DanmakuScope - B站弹幕社会语言学分析工具"""
    if debug:
        log_level = 'DEBUG'
    
    setup_logger(level=log_level)
    apply_saved_prefs()
    
    if debug:
        console.print("[yellow]调试模式已启用[/yellow]")


@cli.command()
@click.argument('input_str')
@click.option('--output', '-o', default=None, help='输出目录')
@click.option('--credential', '-c', default=None, help='B站登录凭证文件（JSON：sessdata/bili_jct/buvid3）')
@click.option('--freq-based', is_flag=True, default=False, help='启用按频次排序采样（默认使用每段前N条）')
@click.option('--top-n', default=None, type=click.IntRange(min=1), help='频次排序时取前N条（默认10）')
@click.option('--no-cache', is_flag=True, default=False, help='禁用爬取缓存，强制重新获取')
@click.option('--no-llm', is_flag=True, default=False, help='跳过 LLM 标注，仅采集原始弹幕、去重语料、分段表与硬统计')
@click.option('--split-pages', is_flag=True, default=False, help='将多P视频的每个分P作为独立视频分别分析（默认合并为一份语料）')
@click.option('--page', default=None, type=click.IntRange(min=1), help='仅分析指定的分P序号（从1开始）')
@click.option('--include-history', is_flag=True, default=False, help='补齐历史弹幕池（需登录，逐日拉取，仅用于单视频或首P）')
def analyze(input_str: str, output: Optional[str], credential: Optional[str], freq_based: bool, top_n: Optional[int], no_cache: bool, no_llm: bool, split_pages: bool, page: Optional[int], include_history: bool):
    """分析单个视频（默认抓取全部分P；支持 BV号/AV号/视频链接/番剧EP链接）"""
    try:
        asyncio.run(_analyze_async(input_str, output, credential, freq_based, top_n, no_cache, no_llm, split_pages, page, include_history))
    except InputParseError as e:
        console.print(f"[red]输入无法解析（支持 BV号/AV号/视频链接/番剧EP链接）: {e}[/red]")
        sys.exit(2)
    except Exception as e:
        console.print(f"[red]分析失败: {e}[/red]")
        logger.error(f"分析失败: {e}", exc_info=True)
        sys.exit(1)


async def _analyze_async(
    input_str: str, 
    output: Optional[str],
    credential_file: Optional[str],
    freq_based: bool = False,
    top_n: Optional[int] = None,
    no_cache: bool = False,
    no_llm: bool = False,
    split_pages: bool = False,
    page: Optional[int] = None,
    include_history: bool = False,
):
    """异步分析单个视频，失败时向上抛出异常"""
    # pipeline 拖入 jieba/pandas/openai 等重型依赖，延迟到实际分析时才导入，
    # 使 config/login/account/corpus/suggest 等轻量命令免于全量加载
    from .pipeline import analyze_video

    def rich_progress_callback(stage: str, message: str):
        console.print(f"[cyan]{stage}[/cyan]: {message}")
    
    result = await analyze_video(
        input_str=input_str,
        output_dir=output,
        credential_file=credential_file,
        freq_based=freq_based,
        top_n=top_n,
        progress_callback=rich_progress_callback,
        no_cache=no_cache,
        no_llm=no_llm,
        split_pages=split_pages,
        page_number=page,
        include_history=include_history,
    )

    if split_pages:
        zips = result.reports.get("split_page_zips") or []
        console.print(f"[cyan]分P独立分析完成，共 {len(zips)} 个报告：[/cyan]")
        for path in zips:
            console.print(f"  {path}")

    # 空结果视为失败（如全部 LLM 调用失败），以退出码反映真实状态
    if not result.zip_valid:
        raise RuntimeError(f"分析未产生有效报告: {input_str}")
    if getattr(result, "analysis_status", "ok") == "failed":
        raise RuntimeError(f"LLM 标注全部失败；原始数据与硬统计已保存: {result.zip_path}")
    if getattr(result, "analysis_status", "ok") == "degraded":
        console.print("[yellow]部分标注降级或缺失，请查看报告中的有效标注数与失败状态。[/yellow]")
    if getattr(result, "analysis_status", "ok") == "skipped":
        console.print("[cyan]已按设置跳过 LLM 标注，报告仅含原始弹幕、去重语料、分段与硬统计。[/cyan]")

    _show_summary(result)
    return result


def _show_summary(result):
    console.print("\n" + "="*60)
    console.print("[bold green]分析完成！[/bold green]")
    console.print("="*60)
    
    console.print("\n[bold]视频信息[/bold]")
    console.print(f"  BV号: {result.bvid}")
    console.print(f"  标题: {result.title}")
    console.print(f"  分区: {result.tname}")
    console.print(f"  标签: {', '.join(result.tags[:5])}")
    
    console.print("\n[bold]分析统计[/bold]")
    console.print(f"  时间段数: {result.segments_count}")
    console.print(f"  聚合组数: {result.aggregated_count}")
    
    if result.zip_path and os.path.exists(result.zip_path):
        console.print("\n[bold]报告打包[/bold]")
        console.print(f"  ZIP文件: {result.zip_path}")
        console.print(f"  文件大小: {os.path.getsize(result.zip_path) / 1024:.1f} KB")
    else:
        console.print("\n[bold]报告文件[/bold]")
        for name, filepath in result.reports.items():
            console.print(f"  {name}: {filepath}")
    
    console.print("\n" + "="*60)


@cli.command()
@click.argument('input_list', nargs=-1)
@click.option('--output', '-o', default=None, help='输出目录')
@click.option('--credential', '-c', default=None, help='B站登录凭证文件（JSON：sessdata/bili_jct/buvid3）')
@click.option('--freq-based', is_flag=True, default=False, help='启用按频次排序采样（默认使用每段前N条）')
@click.option('--top-n', default=None, type=click.IntRange(min=1), help='频次排序时取前N条（默认10）')
@click.option('--no-cache', is_flag=True, default=False, help='禁用爬取缓存，强制重新获取')
@click.option('--split-pages', is_flag=True, default=False, help='将多P视频的每个分P作为独立视频分别分析（默认合并为一份语料）')
@click.option('--include-history', is_flag=True, default=False, help='补齐历史弹幕池（需登录，逐日拉取，仅用于单视频或首P）')
def batch(input_list: tuple, output: Optional[str], credential: Optional[str], freq_based: bool, top_n: Optional[int], no_cache: bool, split_pages: bool, include_history: bool):
    """批量分析多个视频"""
    if not input_list:
        console.print("[red]请提供至少一个输入[/red]")
        sys.exit(1)

    try:
        asyncio.run(_batch_async(list(input_list), output, credential, freq_based, top_n, no_cache, split_pages, include_history))
    except Exception as e:
        console.print(f"[red]批量分析失败: {e}[/red]")
        logger.error(f"批量分析失败: {e}", exc_info=True)
        sys.exit(1)


async def _batch_async(
    input_list: List[str],
    output: Optional[str],
    credential_file: Optional[str],
    freq_based: bool = False,
    top_n: Optional[int] = None,
    no_cache: bool = False,
    split_pages: bool = False,
    include_history: bool = False,
):
    """异步批量分析：单个失败不中断后续任务，最终以退出码反映失败数"""
    console.print(f"[bold]开始批量分析 {len(input_list)} 个视频[/bold]")

    fail_count = 0
    for i, input_str in enumerate(input_list):
        console.print(f"\n[bold blue]视频 {i+1}/{len(input_list)}[/bold blue]")
        try:
            await _analyze_async(
                input_str, output, credential_file, freq_based, top_n, no_cache,
                split_pages=split_pages, include_history=include_history,
            )
        except Exception as e:
            fail_count += 1
            console.print(f"[red]分析失败: {input_str} - {e}[/red]")
            logger.error(f"分析失败: {input_str} - {e}", exc_info=True)
    
    if fail_count:
        console.print(f"[red]批量分析完成，{fail_count}/{len(input_list)} 个失败[/red]")
        sys.exit(1)


# 脚本任务选项白名单（未知键报错，避免拼写错误静默失效）
_SCRIPT_OPTION_KEYS = {
    "analyze": {"output", "credential", "freq_based", "top_n", "no_cache", "no_llm", "split_pages", "page", "include_history"},
    "batch": {"output", "credential", "freq_based", "top_n", "no_cache", "split_pages", "include_history"},
    "plural": {"output", "reuse", "resume"},
    "compare": {"output", "reuse", "resume"},  # plural 旧名兼容
}


def _parse_script_tasks(task_file: str) -> List[Dict]:
    """YAML 任务文件解析与结构校验；仅 safe_load 防任意代码执行"""
    import yaml

    with open(task_file, encoding='utf-8') as f:
        document = yaml.safe_load(f)
    if not isinstance(document, dict) or not isinstance(document.get("tasks"), list) or not document["tasks"]:
        raise ValueError("任务文件须包含非空 tasks 列表")

    tasks = []
    for idx, task in enumerate(document["tasks"], start=1):
        if not isinstance(task, dict):
            raise ValueError(f"第 {idx} 个任务须为映射")
        command = task.get("command")
        if command not in _SCRIPT_OPTION_KEYS:
            raise ValueError(f"第 {idx} 个任务不支持的命令: {command}（可选 analyze/batch/plural）")
        options = task.get("options") or {}
        if not isinstance(options, dict):
            raise ValueError(f"第 {idx} 个任务的 options 须为映射")
        unknown = set(options) - _SCRIPT_OPTION_KEYS[command]
        if unknown:
            raise ValueError(f"第 {idx} 个任务含未知选项: {sorted(unknown)}")
        if command == "analyze":
            if not task.get("input"):
                raise ValueError(f"第 {idx} 个任务（analyze）缺少 input")
        elif command in ("batch", "plural", "compare"):
            inputs = task.get("inputs")
            if not isinstance(inputs, list) or not inputs:
                raise ValueError(f"第 {idx} 个任务（{command}）缺少非空 inputs 列表")
        tasks.append({"command": command, "input": task.get("input", ""),
                      "inputs": task.get("inputs") or [], "options": options})
    return tasks


@cli.command()
@click.argument('task_file')
def script(task_file: str):
    """批量脚本模式：按 YAML 任务文件顺序执行 analyze/batch/plural 任务集，单项失败不中断后续"""
    if not os.path.exists(task_file):
        console.print(f"[red]任务文件不存在: {task_file}[/red]")
        sys.exit(1)
    try:
        tasks = _parse_script_tasks(task_file)
    except Exception as e:
        console.print(f"[red]任务文件解析失败: {e}[/red]")
        sys.exit(1)
    try:
        asyncio.run(_run_script_async(tasks))
    except Exception as e:
        console.print(f"[red]脚本执行失败: {e}[/red]")
        logger.error(f"脚本执行失败: {e}", exc_info=True)
        sys.exit(1)


async def _run_script_async(tasks: List[Dict]):
    """逐任务执行并汇总；_compare_async/_batch_async 以 sys.exit 表达失败，此处捕获转为任务状态"""
    results = []
    for idx, task in enumerate(tasks, start=1):
        command, options = task["command"], task["options"]
        console.print(f"\n[bold blue]脚本任务 {idx}/{len(tasks)}: {command}[/bold blue]")
        try:
            if command == "analyze":
                await _analyze_async(
                    task["input"], options.get("output"), options.get("credential"),
                    options.get("freq_based", False), options.get("top_n"),
                    options.get("no_cache", False), options.get("no_llm", False),
                    options.get("split_pages", False), options.get("page"),
                    options.get("include_history", False),
                )
            elif command == "batch":
                fail_count = 0
                for input_str in task["inputs"]:
                    try:
                        await _analyze_async(
                            input_str, options.get("output"), options.get("credential"),
                            options.get("freq_based", False), options.get("top_n"),
                            options.get("no_cache", False),
                            split_pages=options.get("split_pages", False),
                            include_history=options.get("include_history", False),
                        )
                    except Exception as e:
                        fail_count += 1
                        console.print(f"[red]分析失败: {input_str} - {e}[/red]")
                if fail_count:
                    raise RuntimeError(f"{fail_count}/{len(task['inputs'])} 个视频分析失败")
            else:
                await _compare_async(
                    list(task["inputs"]), options.get("output"),
                    options.get("reuse", True), options.get("resume", False),
                )
            results.append((idx, command, True, ""))
        except SystemExit as e:
            ok = e.code in (0, None)
            results.append((idx, command, ok, "" if ok else f"退出码 {e.code}"))
        except Exception as e:
            results.append((idx, command, False, str(e)))

    table = Table(title="脚本任务汇总")
    table.add_column("#", justify="right")
    table.add_column("命令")
    table.add_column("状态")
    table.add_column("备注", max_width=40, overflow="ellipsis")
    for idx, command, ok, note in results:
        table.add_row(str(idx), command, "[green]成功[/green]" if ok else "[red]失败[/red]", note)
    console.print(table)
    if any(not ok for _, _, ok, _ in results):
        sys.exit(1)


@cli.command()
@click.argument('zip_list', nargs=-1)
@click.option('--output', '-o', default=None, help='语料库聚合表输出目录')
@click.option('--from-index', is_flag=True, default=False, help='从语料库索引登记的全部视频聚合（无需列出 ZIP）')
@click.option('--with-plots', '--with-r', 'with_plots', is_flag=True, default=False, help='同时生成可视化脚本（后端由 VISUALIZATION_BACKEND 配置：python 生成 matplotlib/seaborn 脚本，r 生成 R 脚本）')
def corpus(zip_list: tuple, output: Optional[str], from_index: bool, with_plots: bool):
    """跨视频语料库级聚合（回读单视频 ZIP 报告，按分区输出比较表并打包快照）"""
    from .corpus_builder import CorpusBuilder
    from .reproducibility import ReproManifestBuilder

    if not from_index and not zip_list:
        console.print("[red]请提供至少一个 ZIP 文件，或使用 --from-index 从语料库索引聚合[/red]")
        sys.exit(1)

    try:
        builder = CorpusBuilder()
        if from_index:
            result = builder.build_from_index(output)
        else:
            result = builder.build_from_zips(list(zip_list), output)
        console.print("[bold green]语料库聚合完成[/bold green]")
        console.print(f"  聚合表: {result.csv_path}")
        mode_label = "合并分析（单一分区）" if len(result.tnames) <= 1 else f"比对分析（{len(result.tnames)} 个分区）"
        console.print(f"  模式: {mode_label}")

        extra_files = []
        try:
            extra_files.append(ReproManifestBuilder().write(result.output_dir))
        except OSError as e:
            console.print(f"[yellow]repro_manifest.json 写出失败（不影响聚合产物）: {e}[/yellow]")

        comparison = None
        stats_csv = None
        if get_settings().ENABLE_CORPUS_STATISTICS:
            from .report_schema import STATS_TESTS_FILENAME
            from .statistical_validator import StatisticalValidator
            comparison = StatisticalValidator().corpus_compare(result.videos_csv_path)
            if comparison.enabled:
                stats_csv = comparison.to_csv(os.path.join(result.output_dir, STATS_TESTS_FILENAME))
                extra_files.append(stats_csv)
                console.print(f"  推断检验: {stats_csv}（{len(comparison.rows)} 行，未校正 p 值）")

        try:
            from .reporter import Reporter
            html_path = Reporter(output_dir=result.output_dir).generate_corpus_html_report(result, comparison)
            extra_files.append(html_path)
            console.print(f"  HTML 可视化报告: {html_path}")
        except (OSError, ValueError) as e:
            console.print(f"[yellow]语料库 HTML 报告生成失败（不影响聚合产物）: {e}[/yellow]")

        try:
            from .reporter import Reporter
            meth_path = Reporter(output_dir=result.output_dir).generate_corpus_methodology(result, comparison)
            extra_files.append(meth_path)
            console.print(f"  方法论描述: {meth_path}")
        except OSError as e:
            console.print(f"[yellow]语料库方法论描述生成失败（不影响聚合产物）: {e}[/yellow]")

        if with_plots:
            from .corpus_visualizer import CorpusVisualizer
            script_path = CorpusVisualizer().write_script(result.output_dir)
            extra_files.append(script_path)
            if script_path.endswith('.R'):
                console.print(f"  R 可视化脚本: {script_path}")
                console.print(f"  [dim]运行: Rscript {os.path.basename(script_path)}（需安装 R 与 ggplot2/dplyr/tidyr）[/dim]")
            else:
                console.print(f"  Python 可视化脚本: {script_path}")
                console.print(f"  [dim]运行: python {os.path.basename(script_path)}（需 pip install \"danmaku-analyzer[viz]\"）[/dim]")

        if get_settings().ENABLE_LLM_ANALYSIS_REPORT:
            report_path = asyncio.run(_generate_corpus_llm_report(builder, result, stats_csv))
            if report_path:
                extra_files.append(report_path)
                console.print(f"  LLM 比较分析报告: {report_path}")
            else:
                console.print("[yellow]语料库 LLM 分析报告生成失败（不影响聚合产物）[/yellow]")

        zip_path = builder.package_snapshot(result, extra_files)
        if result.zip_valid:
            console.print(f"  语料库快照: {zip_path}")
            console.print(f"  [dim]已收录 {len(result.source_zip_paths)} 个源视频 ZIP（原文件保留），散落源文件已清理[/dim]")
        else:
            console.print(f"[yellow]快照打包校验失败，散落文件已保留: {zip_path}[/yellow]")
    except Exception as e:
        console.print(f"[red]语料库聚合失败: {e}[/red]")
        logger.error(f"语料库聚合失败: {e}", exc_info=True)
        sys.exit(1)


async def _generate_corpus_llm_report(builder, result, stats_csv_path: Optional[str] = None) -> Optional[str]:
    """生成语料库级 LLM 比较分析报告并落盘，返回文件路径（失败返回 None）"""
    from .reporter import Reporter

    corpus_metadata = builder.build_snapshot_metadata(result)
    return await Reporter(output_dir=result.output_dir).generate_corpus_analysis_report(
        result.csv_path, result.videos_csv_path, corpus_metadata, stats_csv_path
    )


@cli.command()
@click.argument('source_path')
@click.option('--output', '-o', default=None, help='统计表输出目录（默认当前目录）')
@click.option('--top-n', default=30, type=click.IntRange(min=1), help='高频条目取前 N 条')
@click.option('--use-raw', is_flag=True, default=False, help='报告 ZIP 内改用原始弹幕表（默认优先去重语料表）')
def stats(source_path: str, output: Optional[str], top_n: int, use_raw: bool):
    """语料描述性统计：从 CSV 或报告 ZIP 导出汇总、高频文本、书写形式与时间密度表"""
    from .corpus_stats import CorpusStats, load_corpus

    if not os.path.exists(source_path):
        console.print(f"[red]输入文件不存在: {source_path}[/red]")
        sys.exit(1)
    try:
        df = load_corpus(source_path, prefer_dedup=not use_raw)
        paths = CorpusStats(df, top_n=top_n).export(output or os.getcwd())
        console.print(f"[bold green]描述性统计完成[/bold green]（{len(df)} 条）")
        for key, path in paths.items():
            console.print(f"  {key}: {path}")
    except Exception as e:
        console.print(f"[red]统计失败: {e}[/red]")
        logger.error(f"统计失败: {e}", exc_info=True)
        sys.exit(1)


@cli.command()
@click.argument('source_path')
@click.option('--format', '-f', 'fmt', type=click.Choice(['latex', 'apa'], case_sensitive=False), required=True, help='导出格式：latex 表格片段 / apa 统计报告文本')
@click.option('--output', '-o', default=None, help='导出文件输出目录（默认当前目录）')
def export(source_path: str, fmt: str, output: Optional[str]):
    """多格式导出：报告 ZIP 或聚合 CSV → LaTeX 表格片段 / APA 格式统计文本"""
    from .exporter import Exporter

    if not os.path.exists(source_path):
        console.print(f"[red]输入文件不存在: {source_path}[/red]")
        sys.exit(1)
    try:
        out_path = Exporter().export(source_path, fmt, output)
        console.print(f"[bold green]{fmt.upper()} 导出完成[/bold green]: {out_path}")
    except Exception as e:
        console.print(f"[red]导出失败: {e}[/red]")
        logger.error(f"导出失败: {e}", exc_info=True)
        sys.exit(1)


@cli.command(name="plural")
@click.argument('input_list', nargs=-1)
@click.option('--output', '-o', default=None, help='输出目录')
@click.option('--reuse/--no-reuse', default=True, help='复用过往分析数据（默认复用）')
@click.option('--resume', is_flag=True, default=False, help='从进度文件（DATA_ROOT/scheduler/progress.jsonl）继续，跳过已完成视频')
def plural(input_list: tuple, output: Optional[str], reuse: bool, resume: bool):
    """跨视频复数分析：同分区自动合并分析（含冷热区配对/历时检验），跨分区执行比对分析（KW/逐对 MWU/Cliff's delta）"""
    if not input_list:
        console.print("[red]请提供至少一个输入（BV号/URL/AV号）[/red]")
        sys.exit(1)

    try:
        asyncio.run(_compare_async(list(input_list), output, reuse, resume))
    except Exception as e:
        console.print(f"[red]复数分析失败: {e}[/red]")
        logger.error(f"复数分析失败: {e}", exc_info=True)
        sys.exit(1)


# 旧命令名保留为别名，既有脚本与文档引用不受影响
cli.add_command(plural, name="compare")


async def _compare_async(input_list: List[str], output: Optional[str], reuse: bool, resume: bool):
    """异步复数分析：单项失败不中断批次，最终以退出码反映失败数"""
    from .pipeline import compare_videos

    def rich_progress_callback(stage: str, message: str):
        console.print(f"[cyan]{stage}[/cyan]: {message}")

    console.print(f"[bold]开始复数分析 {len(input_list)} 个视频（复用: {'开' if reuse else '关'}，断点续传: {'开' if resume else '关'}）[/bold]")
    result = await compare_videos(
        input_list, reuse=reuse, output_dir=output,
        progress=rich_progress_callback, resume=resume,
    )

    table = Table(title="复数分析逐项结果")
    table.add_column("输入", style="cyan", max_width=30, overflow="ellipsis")
    table.add_column("BV号")
    table.add_column("状态")
    table.add_column("报告 ZIP", max_width=50, overflow="ellipsis")
    for item in result.items:
        if item.ok:
            status = "[green]复用[/green]" if item.reused else "[green]完成[/green]"
        else:
            status = f"[red]失败: {item.error}[/red]"
        table.add_row(item.raw_input, item.bvid, status, item.zip_path)
    console.print(table)

    if result.summary_csv_path:
        console.print(f"  聚合表: {result.summary_csv_path}")
    if result.statistics_csv_path:
        console.print(f"  推断检验: {result.statistics_csv_path}")
    if result.snapshot_path:
        if result.snapshot_valid:
            console.print(f"  语料库快照: {result.snapshot_path}")
        else:
            console.print(f"[yellow]  语料库快照打包校验失败（散落文件已保留）: {result.snapshot_path}[/yellow]")

    fail_count = sum(1 for item in result.items if not item.ok)
    if fail_count:
        console.print(f"[red]复数分析完成，{fail_count}/{len(result.items)} 个失败[/red]")
        sys.exit(1)
    console.print("[bold green]复数分析完成[/bold green]")


@cli.command()
@click.argument('snapshot_a')
@click.argument('snapshot_b')
@click.option('--output', '-o', default=None, help='diff 表输出目录（默认为快照 B 所在目录）')
def diff(snapshot_a: str, snapshot_b: str, output: Optional[str]):
    """语料库快照对比：两份快照 ZIP 或 corpus_videos.csv 的视频级新增/移除/变更"""
    from .corpus_builder import CorpusBuilder

    for path in (snapshot_a, snapshot_b):
        if not os.path.exists(path):
            console.print(f"[red]快照不存在: {path}[/red]")
            sys.exit(1)
    try:
        report = CorpusBuilder().diff(snapshot_a, snapshot_b)
    except Exception as e:
        console.print(f"[red]快照对比失败: {e}[/red]")
        logger.error(f"快照对比失败: {e}", exc_info=True)
        sys.exit(1)

    console.print(f"[bold green]快照对比完成[/bold green]  新增 {len(report.added)} / 移除 {len(report.removed)} / 变更 {len(report.changed)}")
    df = report.to_dataframe()
    if df.empty:
        console.print("[dim]两份快照无差异[/dim]")
        return
    table = Table(title="快照差异明细")
    table.add_column("BV号", style="cyan")
    table.add_column("类型")
    table.add_column("字段")
    table.add_column("旧值", max_width=24, overflow="ellipsis")
    table.add_column("新值", max_width=24, overflow="ellipsis")
    for _, row in df.head(50).iterrows():
        table.add_row(str(row["bvid"]), str(row["change_type"]), str(row["field"]),
                      str(row["old_value"]), str(row["new_value"]))
    console.print(table)
    if len(df) > 50:
        console.print(f"[dim]仅展示前 50 行，完整差异见输出 CSV（共 {len(df)} 行）[/dim]")

    out_dir = output or os.path.dirname(os.path.abspath(snapshot_b))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "corpus_diff.csv")
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    console.print(f"  差异表: {out_path}")


@cli.command()
@click.argument('partitions', nargs=-1)
@click.option('--per-partition', default=10, help='每个分区的候选视频数（默认10）')
@click.option('--gaps-only', is_flag=True, default=False, help='仅显示语料库缺口，不联网拉取候选')
def suggest(partitions: tuple, per_partition: int, gaps_only: bool):
    """语料库补足建议：各分区缺口 + 候选视频（BV号/标题/播放量/弹幕数/发布日期）"""
    from .corpus_suggester import CorpusSuggester

    try:
        suggester = CorpusSuggester()
        if gaps_only:
            gaps = suggester.analyze_gaps()
            candidates = {}
        else:
            result = asyncio.run(suggester.suggest(list(partitions) or None, per_partition))
            gaps, candidates = result.gaps, result.candidates

        _show_gaps(gaps)
        if not gaps_only:
            _show_candidates(candidates)
    except Exception as e:
        console.print(f"[red]建议生成失败: {e}[/red]")
        logger.error(f"建议生成失败: {e}", exc_info=True)
        sys.exit(1)


def _show_gaps(gaps):
    table = Table(title="语料库分区缺口")
    table.add_column("分区", style="cyan")
    table.add_column("已有视频数", justify="right")
    table.add_column("最小要求", justify="right")
    table.add_column("缺口", justify="right")
    for g in gaps:
        style = "green" if g.is_sufficient else "red"
        table.add_row(g.tname, str(g.have), str(g.min_required), f"[{style}]{g.missing}[/{style}]")
    if not gaps:
        table.add_row("（语料库为空）", "0", "-", "-")
    console.print(table)


def _show_candidates(candidates):
    for tname, videos in candidates.items():
        console.print(f"\n[bold]分区「{tname}」候选视频（按弹幕数降序）[/bold]")
        if not videos:
            console.print("  [yellow]未获取到候选（搜索失败或无结果）[/yellow]")
            continue
        table = Table()
        table.add_column("BV号", style="cyan")
        table.add_column("标题", max_width=50, overflow="ellipsis")
        table.add_column("播放量", justify="right")
        table.add_column("弹幕数", justify="right")
        table.add_column("发布日期")
        for c in videos:
            table.add_row(c.bvid, c.title, f"{c.play:,}", f"{c.danmaku_count:,}", c.pubdate)
        console.print(table)
        console.print("  [dim]挑选后可执行: danmaku-analyzer analyze <BV号>[/dim]")


@cli.command()
@click.option('--output', '-o', default=None, help='凭证保存路径（默认 DATA_ROOT/credential.json）')
def login(output: Optional[str]):
    """扫码登录B站，自动获取并保存凭证"""
    try:
        asyncio.run(_login_async(output))
    except Exception as e:
        console.print(f"[red]登录失败: {e}[/red]")
        logger.error(f"登录失败: {e}")
        sys.exit(1)


async def _login_async(output: Optional[str]):
    from .account import qr_login, save_credential

    def status_callback(event: str, message: str):
        if event == "qr_ready":
            _render_qrcode(message)
            console.print("\n[yellow]请使用B站手机客户端扫描二维码登录（二维码有效期约 3 分钟）[/yellow]")
            console.print(f"[dim]若终端无法显示二维码，可在浏览器打开:\n{message}[/dim]")
        elif event == "scanned":
            console.print(f"[cyan]{message}[/cyan]")

    credential = await qr_login(status_callback=status_callback)
    path = save_credential(credential, output)
    console.print(f"[bold green]登录成功，凭证已保存: {path}[/bold green]")
    console.print("[dim]analyze/batch 未指定 --credential 时将自动使用该凭证[/dim]")


def _render_qrcode(url: str):
    """终端渲染二维码：每模块双字符保证宽高比，反色输出保证任意终端主题下的对比度；qrcode 库缺失时静默降级"""
    try:
        import qrcode
    except ImportError:
        logger.warning("qrcode 库未安装，跳过终端二维码渲染")
        return
    qr = qrcode.QRCode(border=2)
    qr.add_data(url)
    rows = [
        "\x1b[7m" + "".join("██" if cell else "  " for cell in row) + "\x1b[0m"
        for row in qr.get_matrix()
    ]
    try:
        print("\n".join(rows))
    except UnicodeEncodeError:
        try:
            ascii_rows = ["".join("##" if cell else "  " for cell in row) for row in qr.get_matrix()]
            print("\n".join(ascii_rows))
        except UnicodeEncodeError:
            logger.warning("终端编码不支持二维码字符，请使用下方链接登录")


@cli.command()
def account():
    """显示已保存的B站凭证状态"""
    from .account import load_credential, fetch_account_info, default_credential_path

    credential = load_credential()
    if not credential:
        console.print(f"[yellow]未找到有效凭证（{default_credential_path()}），请先执行 login[/yellow]")
        sys.exit(1)

    info = asyncio.run(fetch_account_info(credential["sessdata"]))
    if info["is_login"]:
        console.print(f"[bold green]凭证有效[/bold green]  用户: {info['uname']} (mid: {info['mid']})")
    else:
        console.print("[red]凭证已失效，请重新执行 login[/red]")
        sys.exit(1)


@cli.command()
def logout():
    """退出B站登录：通知B站服务端失效会话并删除本地凭证文件（credential.json）"""
    from .account import load_credential, logout as account_logout, remote_logout

    credential = load_credential()
    if not credential:
        console.print("[yellow]当前无已保存的登录凭证，无需退出[/yellow]")
        return

    try:
        remote_ok = asyncio.run(remote_logout(credential))
    except Exception as e:
        remote_ok = False
        logger.warning(f"B站服务端退出失败，仅删除本地凭证: {e}")

    account_logout()
    if remote_ok:
        console.print("[bold green]已退出登录：B站服务端会话已失效，本地凭证文件已删除[/bold green]")
    else:
        console.print("[yellow]B站服务端退出失败，已删除本地凭证（该凭证在B站侧可能仍有效直至过期）[/yellow]")


@cli.command()
def version():
    """显示版本信息"""
    console.print(f"[bold]DanmakuScope[/bold] v{__version__}")
    console.print(f"Prompt 版本: {get_llm_settings().PROMPT_VERSION}")
    console.print(f"Python 版本: {sys.version}")


@cli.command()
def config():
    """显示当前配置"""
    settings = get_settings()
    llm_cfg = get_llm_settings()
    
    table = Table(title="当前配置")
    table.add_column("配置项", style="cyan")
    table.add_column("值", style="green")
    
    table.add_row("MOE", str(settings.MOE))
    table.add_row("置信水平", str(settings.CONFIDENCE_LEVEL))
    table.add_row("切分模式", settings.SEGMENTATION_MODE)
    table.add_row("最小段样本", str(settings.MIN_SEGMENT_SAMPLES))
    table.add_row("弹幕采样策略", "频次排序" if settings.ENABLE_FREQ_BASED_SAMPLING else "每段前N条")
    table.add_row("段内批量推理", "开启" if settings.ENABLE_BATCH_SEGMENT_ANALYSIS else "关闭")
    table.add_row("TOP_N", str(settings.TOP_N))
    table.add_row("复杂LLM模型", llm_cfg.COMPLEX_LLM_MODEL)
    table.add_row("简单LLM模型", llm_cfg.SIMPLE_LLM_MODEL)
    table.add_row("双路推理", "开启" if llm_cfg.ENABLE_DUAL_PATH else "关闭")
    table.add_row("JSD低阈值", str(llm_cfg.JSD_THRESHOLD_LOW))
    table.add_row("JSD中阈值", str(llm_cfg.JSD_THRESHOLD_MEDIUM))
    table.add_row("复杂LLM超时", f"{llm_cfg.COMPLEX_LLM_TIMEOUT}s")
    table.add_row("简单LLM超时", f"{llm_cfg.SIMPLE_LLM_TIMEOUT}s")
    table.add_row("微语境窗口", f"{settings.CONTEXT_TIME_WINDOW}s")
    table.add_row("最大Context Tokens", str(settings.MAX_CONTEXT_TOKENS))
    table.add_row("LLM分析报告", "开启" if settings.ENABLE_LLM_ANALYSIS_REPORT else "关闭")
    if settings.ENABLE_LLM_ANALYSIS_REPORT:
        table.add_row("分析报告模型", llm_cfg.ANALYSIS_REPORT_LLM_MODEL)
        table.add_row("报告LLM超时", f"{llm_cfg.ANALYSIS_REPORT_LLM_TIMEOUT}s")
    table.add_row("语料库级推断统计", "开启" if settings.ENABLE_CORPUS_STATISTICS else "关闭")
    table.add_row("每分区最少视频数", str(settings.CORPUS_MIN_VIDEOS_PER_PARTITION))
    table.add_row("冷热区策略", settings.CORPUS_ZONE_POLICY)
    table.add_row("按发布时间分桶", "开启" if settings.ENABLE_TEMPORAL_GROUPING else "关闭")
    if settings.ENABLE_TEMPORAL_GROUPING:
        table.add_row("分桶粒度", settings.TEMPORAL_GRANULARITY)
    table.add_row("调度器并发数", str(settings.SCHEDULER_WORKERS))
    table.add_row("可视化脚本后端", settings.VISUALIZATION_BACKEND)
    
    console.print(table)


def main():
    """主入口（pyproject.toml [project.scripts] 指向此处）"""
    cli()
