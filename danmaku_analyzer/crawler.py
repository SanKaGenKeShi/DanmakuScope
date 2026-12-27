"""
爬虫模块 - 抓取B站弹幕及视频元数据
支持 BV号、AV号、完整链接解析
"""

import asyncio
import hashlib
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from typing import Callable, List, Optional, Literal
from pydantic import BaseModel, Field, ConfigDict, field_serializer, field_validator

from bilibili_api import video, Credential, HEADERS
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from .partitions import TID_TO_TNAME
from .utils.logger import get_logger
from .utils.normalize import normalize_text

logger = get_logger(__name__)


class VideoMeta(BaseModel):
    """视频元数据模型"""
    model_config = ConfigDict(strict=False, frozen=True)
    
    bvid: str = Field(min_length=1, description="BV号")
    title: str = Field(description="视频标题")
    tname: str = Field(description="官方一级分区 - 唯一硬分组变量")
    tags: List[str] = Field(default_factory=list, description="用户自定义标签列表 - 仅用作 LLM 提示上下文，不聚类")
    pubdate: datetime = Field(description="发布时间")
    view_count: int = Field(default=0, description="播放量")
    like_count: int = Field(default=0, description="点赞数")
    cid: int = Field(default=0, description="主分P cid（内部透传，避免弹幕兜底路径重复请求 get_info）")
    pages: List[dict] = Field(default_factory=list, description="分P列表（page/cid/part/duration）")
    total_duration: float = Field(default=0.0, description="整系列累计时长（秒）")
    
    @field_serializer('pubdate')
    def serialize_pubdate(self, v: datetime) -> str:
        return v.isoformat()


class DanmakuItem(BaseModel):
    """弹幕数据模型"""
    model_config = ConfigDict(strict=False, frozen=True)
    
    uid_hash: str = Field(description="用户UID哈希，若为 0 则标记为 unknown_device")
    content: str = Field(description="弹幕内容")
    time_sec: float = Field(description="弹幕出现时间（秒）")
    identity_type: Literal["real_user", "unknown_device"] = Field(description="身份类型")
    page: int = Field(default=1, description="分P序号（从1开始）")
    part: str = Field(default="", description="分P标题")
    source: Literal["current", "history"] = Field(default="current", description="弹幕来源：当前池或历史池")

    @field_validator('time_sec')
    @classmethod
    def guard_time_sec(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"time_sec 不能为负: {v}")
        return v

    @field_serializer('time_sec')
    def serialize_time_sec(self, v: float) -> float:
        return round(v, 3)


class BilibiliCrawler:
    
    def __init__(self, credential: Optional[Credential] = None):
        self.credential = credential
    
    async def fetch_video_metadata(self, bvid: str) -> VideoMeta:
        """获取视频元数据（分区名优先用 API tname，为空则 tid 映射兜底）"""
        logger.info(f"开始获取视频元数据: {bvid}")
        
        try:
            v = video.Video(bvid=bvid, credential=self.credential)
            info = await v.get_info()
            
            tags = []
            try:
                tag_info = await v.get_tags()
                tags = [tag["tag_name"] for tag in tag_info]
            except Exception as e:
                logger.warning(f"获取标签失败: {e}")
            
            tname = info.get("tname", "") or ""
            if not tname:
                tid = info.get("tid", 0)
                tname = TID_TO_TNAME.get(tid, "")
                if tname:
                    logger.info(f"tname 为空，通过 tid={tid} 映射得到分区: {tname}")
                else:
                    logger.warning(f"tname 为空且 tid={tid} 无映射，分区未知")

            raw_pages = info.get("pages", [])
            pages = [
                {
                    "page": int(p.get("page", idx + 1)),
                    "cid": int(p.get("cid", 0)),
                    "part": str(p.get("part", "")),
                    "duration": float(p.get("duration", 0)),
                }
                for idx, p in enumerate(raw_pages)
            ]
            cid = info.get("cid", 0)
            if not cid and pages:
                cid = pages[0]["cid"]

            meta = VideoMeta(
                bvid=bvid,
                title=info.get("title", ""),
                tname=tname,
                tags=tags,
                pubdate=datetime.fromtimestamp(info.get("pubdate", 0)),
                view_count=info.get("stat", {}).get("view", 0),
                like_count=info.get("stat", {}).get("like", 0),
                cid=cid,
                pages=pages,
                total_duration=float(info.get("duration", 0)) or sum(p["duration"] for p in pages),
            )
            
            logger.info(f"视频元数据获取成功: {meta.title} (分区: {meta.tname})")
            return meta
            
        except Exception as e:
            logger.error(f"获取视频元数据失败: {e}")
            raise
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def fetch_danmaku(
        self, bvid: str, cid: Optional[int] = None,
        page: int = 1, part: str = "",
    ) -> tuple[List[DanmakuItem], Literal["protobuf", "xml"]]:
        """protobuf 分段接口拉取全量弹幕，失败回退 XML（返回来源标记）；两路均失败时 tenacity 指数退避重试"""
        logger.info(f"开始获取弹幕（protobuf 分段接口），BVID: {bvid}, P{page}, CID: {cid}")

        try:
            v = video.Video(bvid=bvid, credential=self.credential)

            raw_danmakus = await v.get_danmakus(cid=cid)

            danmaku_list = self._convert_danmakus(raw_danmakus, page=page, part=part)

            logger.info(f"弹幕获取成功，共 {len(danmaku_list)} 条")
            return danmaku_list, "protobuf"

        except Exception as e:
            logger.warning(f"protobuf 接口获取弹幕失败: {e}，回退到 XML 接口")
            danmaku_list = await self._fetch_danmaku_xml_fallback(bvid, cid)
            return [d.model_copy(update={"page": page, "part": part}) for d in danmaku_list], "xml"

    def _convert_danmakus(self, raw_danmakus, page: int = 1, part: str = "") -> List[DanmakuItem]:
        """bilibili-api Danmaku 对象 → 内部 DanmakuItem"""
        danmaku_list = []
        
        for dm in raw_danmakus:
            # crc32_id 是发送者 UID 的 CRC32 哈希
            crc32_id = getattr(dm, 'crc32_id', '') or ''
            uid = getattr(dm, 'uid', -1)
            
            if crc32_id and crc32_id != '0':
                uid_hash = crc32_id
                identity_type = "real_user"
            elif uid and uid > 0:
                uid_hash = hashlib.md5(str(uid).encode()).hexdigest()[:16]
                identity_type = "real_user"
            else:
                uid_hash = "unknown_device"
                identity_type = "unknown_device"
            
            content = normalize_text(getattr(dm, 'text', '') or '')
            if not content:
                continue
            
            time_sec = getattr(dm, 'dm_time', 0.0) or 0.0
            
            danmaku = DanmakuItem(
                uid_hash=uid_hash,
                content=content,
                time_sec=time_sec,
                identity_type=identity_type,
                page=page,
                part=part,
            )
            danmaku_list.append(danmaku)
        
        return danmaku_list
    
    async def _fetch_danmaku_xml_fallback(self, bvid: str, cid: Optional[int] = None) -> List[DanmakuItem]:
        """XML 接口兜底（上限约 1000 条）"""
        if cid is None:
            cid = await self._fetch_video_cid(bvid)
        
        logger.info(f"使用 XML 兜底接口获取弹幕，CID: {cid}")
        url = f"https://comment.bilibili.com/{cid}.xml"
        
        async with httpx.AsyncClient() as client:
            response = await client.get(url, headers=HEADERS)
            response.raise_for_status()
        
        danmaku_list = self._parse_danmaku_xml(response.text)
        logger.info(f"XML 兜底获取完成，共 {len(danmaku_list)} 条（注意：此接口有数量上限）")
        return danmaku_list
    
    def _parse_danmaku_xml(self, xml_content: str) -> List[DanmakuItem]:
        danmaku_list = []
        skipped_count = 0
        
        try:
            root = ET.fromstring(xml_content)
            
            for d_elem in root.findall(".//d"):
                attrs = d_elem.get("p", "").split(",")
                if len(attrs) < 8:
                    skipped_count += 1
                    continue
                
                time_sec = float(attrs[0])
                uid_str = attrs[6]  # 用户ID哈希
                
                if uid_str == "0" or uid_str == "":
                    uid_hash = "unknown_device"
                    identity_type = "unknown_device"
                else:
                    uid_hash = hashlib.md5(uid_str.encode()).hexdigest()[:16]
                    identity_type = "real_user"
                
                content = normalize_text(d_elem.text or "")
                if not content:
                    skipped_count += 1
                    continue

                danmaku = DanmakuItem(
                    uid_hash=uid_hash,
                    content=content,
                    time_sec=time_sec,
                    identity_type=identity_type,
                )
                danmaku_list.append(danmaku)
            
        except Exception as e:
            logger.error(f"解析弹幕XML失败: {e}")
            raise
        
        if skipped_count:
            logger.warning(f"XML 弹幕解析跳过 {skipped_count} 条无效记录（p 属性字段 < 8 或内容为空）")
        
        return danmaku_list
    
    async def _fetch_video_cid(self, bvid: str) -> int:
        try:
            v = video.Video(bvid=bvid, credential=self.credential)
            info = await v.get_info()
            cid = info.get("cid", 0)
            
            if cid == 0:
                pages = info.get("pages", [])
                if pages:
                    cid = pages[0].get("cid", 0)
            
            return cid
            
        except Exception as e:
            logger.error(f"获取视频CID失败: {e}")
            raise
    
    async def fetch_history_danmaku(
        self,
        bvid: str,
        cid: int,
        progress: Optional[Callable[[str, str], None]] = None,
    ) -> dict:
        """逐日拉取历史弹幕池并按弹幕 ID 去重；返回 items/total_days/failed_days"""
        if self.credential is None or not getattr(self.credential, "sessdata", ""):
            raise ValueError("历史弹幕接口需要 B 站登录凭证，请先执行 login")
        v = video.Video(bvid=bvid, credential=self.credential)
        day_set = set()
        cursor = date(2024, 1, 1)
        today = date.today()
        while cursor <= today:
            try:
                days = await v.get_history_danmaku_index(cid=cid, date=cursor)
                day_set.update(days or [])
            except Exception as e:
                logger.warning(f"历史弹幕索引获取失败 {cursor.strftime('%Y-%m')}: {e}")
            cursor = date(cursor.year + (cursor.month // 12), (cursor.month % 12) + 1, 1)

        sorted_days = sorted(day_set)
        if progress:
            progress("历史弹幕", f"发现 {len(sorted_days)} 个历史日期，开始逐日补齐")
        logger.info(f"历史弹幕日期索引: {len(sorted_days)} 天")

        by_id = {}
        failed_days = []
        for idx, day_str in enumerate(sorted_days, 1):
            day = date.fromisoformat(day_str)
            raw = []
            for attempt in range(3):
                try:
                    raw = await v.get_danmakus(cid=cid, date=day)
                    break
                except Exception as e:
                    if attempt == 2:
                        logger.warning(f"历史弹幕获取失败 {day_str}: {e}")
                        failed_days.append(day_str)
                    else:
                        await asyncio.sleep(0.6 * (attempt + 1))
            for dm in raw:
                dm_id = getattr(dm, "id_", 0) or getattr(dm, "id_str", "")
                if dm_id:
                    by_id.setdefault(dm_id, dm)
            if progress and idx % 100 == 0:
                progress("历史弹幕", f"{idx}/{len(sorted_days)} 天，累计 {len(by_id)} 条去重弹幕")
            await asyncio.sleep(0.05)

        items = []
        for dm in by_id.values():
            uid_hash, identity_type = self._resolve_uid(dm)
            content = normalize_text(getattr(dm, "text", "") or "")
            if not content:
                continue
            items.append(DanmakuItem(
                uid_hash=uid_hash,
                content=content,
                time_sec=float(getattr(dm, "dm_time", 0.0) or 0.0),
                identity_type=identity_type,
                source="history",
            ))
        logger.info(f"历史弹幕补齐完成: {len(items)} 条（按弹幕 ID 去重），失败 {len(failed_days)}/{len(sorted_days)} 天")
        if progress:
            progress("历史弹幕", f"补齐完成: {len(items)} 条，失败 {len(failed_days)}/{len(sorted_days)} 天")
        return {
            "items": items,
            "total_days": len(sorted_days),
            "failed_days": failed_days,
        }

    @staticmethod
    def _resolve_uid(dm) -> tuple[str, str]:
        crc32_id = getattr(dm, 'crc32_id', '') or ''
        uid = getattr(dm, 'uid', -1)
        if crc32_id and crc32_id != '0':
            return crc32_id, "real_user"
        if uid and uid > 0:
            return hashlib.md5(str(uid).encode()).hexdigest()[:16], "real_user"
        return "unknown_device", "unknown_device"

    async def fetch_all(
        self, bvid: str, all_pages: bool = True,
        page_number: Optional[int] = None,
    ) -> tuple[VideoMeta, List[DanmakuItem], Literal["protobuf", "xml"]]:
        """抓取弹幕：all_pages=True 遍历全部分P并合并（时间轴按累计时长偏移）；page_number 指定单个分P"""
        meta = await self.fetch_video_metadata(bvid)
        page_specs = meta.pages or [{"page": 1, "cid": meta.cid, "part": "", "duration": meta.total_duration}]
        if page_number is not None:
            page_specs = [p for p in page_specs if p["page"] == page_number]
            if not page_specs:
                raise ValueError(f"视频 {bvid} 不存在分P {page_number}")
        elif not all_pages:
            page_specs = page_specs[:1]

        danmaku_list: List[DanmakuItem] = []
        source: Literal["protobuf", "xml"] = "protobuf"
        offset = 0.0
        for spec in page_specs:
            items, page_source = await self.fetch_danmaku(
                bvid, cid=spec["cid"] or None, page=spec["page"], part=spec["part"],
            )
            if page_source == "xml":
                source = "xml"
            if offset > 0 and items:
                items = [d.model_copy(update={"time_sec": d.time_sec + offset}) for d in items]
            danmaku_list.extend(items)
            offset += spec["duration"]
            logger.info(f"分P {spec['page']} 完成: {len(items)} 条，累计 {len(danmaku_list)} 条")

        return meta, danmaku_list, source

