"""
输入解析器单元测试
"""

from danmaku_analyzer.utils.input_parser import InputParser, InputType, ParsedInput


class TestInputParser:
    """输入解析器测试类"""
    
    def setup_method(self):
        """测试前准备"""
        self.parser = InputParser()
    
    def test_parse_bv(self):
        """测试 BV 号解析"""
        # 标准 BV 号
        result = self.parser.parse("BV1xx411c7mD")
        assert result.input_type == InputType.BV
        assert result.bvid == "BV1xx411c7mD"
        
        # 小写 BV 号
        result = self.parser.parse("bv1xx411c7mD")
        assert result.input_type == InputType.BV
        assert result.bvid == "BV1xx411c7mD"
        
        # 无前缀
        result = self.parser.parse("1xx411c7mD")
        assert result.input_type == InputType.UNKNOWN
    
    def test_parse_av(self):
        """测试 AV 号解析"""
        # 标准 AV 号
        result = self.parser.parse("av12345")
        assert result.input_type == InputType.AV
        assert result.avid == 12345
        
        # 大写 AV 号
        result = self.parser.parse("AV12345")
        assert result.input_type == InputType.AV
        assert result.avid == 12345
        
        # 无前缀数字
        result = self.parser.parse("12345")
        assert result.input_type == InputType.UNKNOWN
    
    def test_parse_url(self):
        """测试 URL 解析"""
        # 标准视频链接
        result = self.parser.parse("https://www.bilibili.com/video/BV1xx411c7mD")
        assert result.input_type == InputType.URL
        assert result.bvid == "BV1xx411c7mD"
        
        # AV 号链接
        result = self.parser.parse("https://www.bilibili.com/video/av12345")
        assert result.input_type == InputType.URL
        assert result.avid == 12345
        
        # 嵌入链接
        result = self.parser.parse("https://player.bilibili.com/player.html?bvid=BV1xx411c7mD")
        assert result.input_type == InputType.URL
        assert result.bvid == "BV1xx411c7mD"
    
    def test_parse_empty(self):
        """测试空输入"""
        result = self.parser.parse("")
        assert result.input_type == InputType.UNKNOWN
        
        result = self.parser.parse("   ")
        assert result.input_type == InputType.UNKNOWN
    
    def test_parse_invalid(self):
        """测试无效输入"""
        result = self.parser.parse("invalid_input")
        assert result.input_type == InputType.UNKNOWN
        
        result = self.parser.parse("https://www.example.com")
        assert result.input_type == InputType.UNKNOWN
    
    def test_parsed_input_to_dict(self):
        """测试 ParsedInput 转字典"""
        parsed = ParsedInput(
            input_type=InputType.BV,
            bvid="BV1XX411C7MD",
            avid=None,
            original_input="BV1xx411c7mD"
        )
        
        result = parsed.to_dict()
        assert result["input_type"] == "bv"
        assert result["bvid"] == "BV1XX411C7MD"
        assert result["avid"] is None
        assert result["original_input"] == "BV1xx411c7mD"


class TestInputParserEdgeCases:
    """边界情况测试"""
    
    def setup_method(self):
        """测试前准备"""
        self.parser = InputParser()
    
    def test_bv_with_extra_spaces(self):
        """测试带空格的 BV 号"""
        result = self.parser.parse("  BV1xx411c7mD  ")
        assert result.input_type == InputType.BV
        assert result.bvid == "BV1xx411c7mD"
    
    def test_url_with_query_params(self):
        """测试带查询参数的 URL"""
        result = self.parser.parse(
            "https://www.bilibili.com/video/BV1xx411c7mD?spm_id_from=333.999.0.0"
        )
        assert result.input_type == InputType.URL
        assert result.bvid == "BV1xx411c7mD"
    
    def test_av_with_large_number(self):
        """测试大数字 AV 号"""
        result = self.parser.parse("av999999999")
        assert result.input_type == InputType.AV
        assert result.avid == 999999999

    def test_bangumi_ep_url(self):
        """番剧 EP 链接识别为 ep_id，避免被误读为 AV 号"""
        result = self.parser.parse(
            "https://www.bilibili.com/bangumi/play/ep1349281?spm_id_from=333.337.search-card.all.click"
        )
        assert result.input_type == InputType.URL
        assert result.ep_id == "1349281"
        assert result.avid is None
        assert result.bvid is None

    def test_fetch_all_merges_pages_with_offset(self):
        """多P合并：按累计时长偏移时间轴，并标注分P序号与标题"""
        import asyncio
        from datetime import datetime
        from danmaku_analyzer.crawler import BilibiliCrawler, DanmakuItem, VideoMeta

        crawler = BilibiliCrawler()

        async def fake_metadata(bvid):
            return VideoMeta(
                bvid=bvid, title="t", tname="游戏", pubdate=datetime(2025, 1, 1),
                cid=11, pages=[
                    {"page": 1, "cid": 11, "part": "P1", "duration": 100.0},
                    {"page": 2, "cid": 22, "part": "P2", "duration": 200.0},
                ], total_duration=300.0,
            )

        async def fake_danmaku(bvid, cid=None, page=1, part=""):
            return [DanmakuItem(uid_hash="u", content=f"P{page}", time_sec=5.0,
                                identity_type="real_user", page=page, part=part)], "protobuf"

        crawler.fetch_video_metadata = fake_metadata
        crawler.fetch_danmaku = fake_danmaku
        _, items, _ = asyncio.run(crawler.fetch_all("BV1xx"))
        assert len(items) == 2
        assert [(d.page, d.time_sec, d.part) for d in items] == [(1, 5.0, "P1"), (2, 105.0, "P2")]


def test_history_failed_days_summary(monkeypatch):
    """历史弹幕抓取汇总失败天数，供进度与元数据披露"""
    import asyncio
    from datetime import date
    from danmaku_analyzer.crawler import BilibiliCrawler, DanmakuItem

    class FakeVideo:
        def __init__(self, bvid=None, credential=None):
            pass

        async def get_history_danmaku_index(self, cid, date=None):
            return ["2025-01-01", "2025-01-02"]

        async def get_danmakus(self, cid, date=None):
            if date == date.fromisoformat("2025-01-02"):
                raise RuntimeError("限流")
            dm = type("DM", (), {"id_": 1, "text": "弹幕", "dm_time": 1.0, "crc32_id": "u1", "uid": 0})()
            return [dm]

    monkeypatch.setattr("danmaku_analyzer.crawler.video.Video", FakeVideo)
    cred = type("Cred", (), {"sessdata": "x"})()
    result = asyncio.run(BilibiliCrawler(credential=cred).fetch_history_danmaku("BV1xx411c7mD", 123))
    assert result["total_days"] == 2
    assert result["failed_days"] == ["2025-01-02"]
    assert len(result["items"]) == 1
    assert result["items"][0].source == "history"
