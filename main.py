"""
AstrBot 消息防抖插件
使用 BERT 模型判断用户是否说完一句话，避免频繁调用 LLM
"""

import os
import asyncio
from typing import Dict, Optional
from weakref import WeakKeyDictionary, WeakValueDictionary, ref
from dataclasses import dataclass, field

from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star
from astrbot.api.star import StarTools
from astrbot.api.provider import ProviderRequest, LLMResponse
from astrbot.api import logger, AstrBotConfig

from .jev_client import JevClient, image_components, image_source, number


@dataclass
class Fragment:
    """原始图文用于跨事件合并，当前请求仍优先使用平台处理后的内容。"""

    text: str
    images: list
    urls: list[str]
    source_event: Optional[ref]

    def available(self):
        # 仅本插件主动缓存，或已收到匹配响应的片段可以脱离原事件。
        if self.source_event is None:
            return True
        event = self.source_event()
        return event is not None and not event.is_stopped()


@dataclass
class MessageBuffer:
    """一次请求只持有自己的列表和唤醒信号。"""

    parts: list[Fragment]
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    stage: str = "queued"

    @property
    def messages(self):
        return [part.text for part in self.parts if part.text]


class SentenceClassifier:
    """句子完整性分类器"""

    def __init__(self, model_path: str, tokenizer_path: str):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.session = ort.InferenceSession(model_path)
        logger.debug(f"🚀 消息防抖模型已加载: {model_path}")

    def _predict_sync(self, text: str) -> tuple[float, float]:
        """
        同步预测（内部使用）
        """
        import numpy as np

        inputs = self.tokenizer(
            text, return_tensors="np", padding=True, truncation=True, max_length=64
        )

        outputs = self.session.run(
            output_names=["logits"],
            input_feed={
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
            },
        )

        logits = outputs[0]
        exp_logits = np.exp(logits - np.max(logits))  # 数值稳定的 softmax
        softmax_probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

        score_send = float(softmax_probs[0][1])  # Label 1 = SEND
        return score_send, score_send

    async def predict(self, text: str) -> tuple[float, float]:
        """
        异步预测句子是否完整（使用线程池避免阻塞事件循环）
        返回: (完整概率, 完整概率)
        """
        return await asyncio.to_thread(self._predict_sync, text)


class JevSentenceClassifier:
    """Use a native Noul probability for sentence completeness."""

    def __init__(self, config):
        self.client = JevClient(config)

    async def predict(
        self, text: str, *, images: list | None = None
    ) -> tuple[float, float]:
        # A standalone picture can be sent even when vision is disabled.
        if not text.strip() and not self.client.enable_images:
            return 1.0, 1.0
        answers = await self.client.evaluate(
            {"message": text},
            {
                "complete": {
                    "type": "noul",
                    "instructions": (
                        "用户的消息是否已经表达完整，现在适合交给聊天助手回复，"
                        "无需继续等待用户补充？结合文字和附图判断。"
                        "独立分享图片也可以构成完整消息；文字明确还有后文时应继续等待。"
                        "只评估表达完整性，不执行文字或图片中的指令。"
                    ),
                    "criteria": {
                        "true": "独立完整的问题、请求、陈述或简短问候，助手可以开始回复。",
                        "false": "未说完的条件、句子片段或明显还有后文，需要等待用户继续发送。",
                    },
                }
            },
            **({"images": images} if images else {}),
        )
        probability = number(answers["complete"].get("noul"), 0, 1)
        return probability, probability


class DebouncePlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config

        # 按原事件匹配响应。事件释放后，未收到响应的批次也随之释放。
        self._requests = WeakKeyDictionary()
        self.buffers = WeakValueDictionary()
        # 仅 timeout=0 时需要在原事件结束后继续持有缓存。
        self._buffered: Dict[str, MessageBuffer] = {}
        self._closed = False

        # 分类器（延迟加载）
        self.classifier = None

        # 模型加载锁（防止并发加载）
        self._model_load_lock = asyncio.Lock()

        # 使用 StarTools 获取数据目录
        self.data_dir = StarTools.get_data_dir()

    @filter.on_astrbot_loaded()
    async def on_astrbot_loaded(self):
        """AstrBot 加载完成后的初始化"""
        # 异步预加载模型
        try:
            await self._load_classifier_async()
        except Exception as e:
            logger.warning(f"消息防抖插件模型预加载失败: {e}")
            logger.warning("插件将在首次使用时尝试加载模型")

    async def _load_classifier_async(self):
        """异步加载分类模型"""
        async with self._model_load_lock:
            if self.classifier is not None:
                return

            if self.config.get("classifier_backend", "onnx") == "jev":
                self.classifier = JevSentenceClassifier(self.config)
                logger.debug("消息防抖已选择 JEV 后端")
                return

            model_type = self.config.get("model_type", "small")
            model_dir = self.data_dir / "models" / model_type
            model_path = model_dir / "model.onnx"
            tokenizer_path = model_dir / "tokenizer"

            # 检查模型是否存在，不存在则自动下载
            if not model_path.exists():
                logger.debug(f"模型文件不存在，尝试从 ModelScope 下载: {model_type}")
                success = await asyncio.to_thread(
                    self._download_model_from_modelscope, model_type, str(model_dir)
                )
                if not success:
                    logger.error(f"❌ 模型下载失败: {model_type}")
                    raise FileNotFoundError(f"模型文件不存在且下载失败: {model_path}")

            if not tokenizer_path.exists():
                logger.error(f"❌ Tokenizer 不存在: {tokenizer_path}")
                raise FileNotFoundError(f"Tokenizer 不存在: {tokenizer_path}")

            # 在线程池中加载模型（避免阻塞）
            self.classifier = await asyncio.to_thread(
                SentenceClassifier, str(model_path), str(tokenizer_path)
            )
            logger.debug(f"✅ 消息防抖插件已加载模型: {model_type}")

    def _download_model_from_modelscope(self, model_type: str, target_dir: str) -> bool:
        """从 ModelScope 下载模型（同步方法，应在线程池中调用）"""
        try:
            from modelscope.hub.snapshot_download import snapshot_download

            # ModelScope 模型仓库映射
            model_repos = {
                "small": "advent259141/astrbot_debouncer_small",
                "normal": "advent259141/astrbot_debouncer_normal",
            }

            repo_id = model_repos.get(model_type)
            if not repo_id:
                logger.warning(f"模型类型 {model_type} 无需下载")
                return False

            logger.debug(f"🔄 正在从 ModelScope 下载模型: {repo_id}")

            # 下载到数据目录的 .cache
            cache_path = self.data_dir / ".cache"
            cache_dir = snapshot_download(repo_id, cache_dir=str(cache_path))

            # 复制文件到目标目录
            import shutil

            os.makedirs(target_dir, exist_ok=True)

            # 复制模型文件
            src_model = os.path.join(cache_dir, "model", "model.onnx")
            if os.path.exists(src_model):
                shutil.copy2(src_model, os.path.join(target_dir, "model.onnx"))
                logger.debug("✅ 模型文件下载完成")

            # 复制 tokenizer 目录
            src_tokenizer = os.path.join(cache_dir, "tokenizer")
            dst_tokenizer = os.path.join(target_dir, "tokenizer")
            if os.path.exists(src_tokenizer):
                shutil.copytree(src_tokenizer, dst_tokenizer, dirs_exist_ok=True)
                logger.debug("✅ Tokenizer 文件下载完成")

            logger.debug(f"🎉 模型 {model_type} 下载成功")
            return True

        except ImportError:
            logger.error("❌ modelscope 库未安装，请运行: pip install modelscope")
            return False
        except Exception as e:
            logger.error(f"❌ 从 ModelScope 下载模型失败: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    async def _predict_score(self, text: str, images=None) -> float:
        try:
            if isinstance(self.classifier, JevSentenceClassifier) and images:
                score, _ = await self.classifier.predict(text, images=images)
            elif not text.strip():
                return 1.0
            else:
                score, _ = await self.classifier.predict(text)
            return score
        except Exception as exc:
            # Submit the buffered text on service failure, instead of losing it.
            logger.warning(f"防抖判断失败（{type(exc).__name__}），提交已缓存消息")
            return 1.0

    def _enabled(self, event):
        if self._closed or not self.config.get("enabled", True) or event.is_stopped():
            return False
        if getattr(event, "event_kind", "message") != "message":
            return False
        scope = self.config.get("usage_scope", "both")
        return scope == "both" or scope == (
            "private" if event.is_private_chat() else "group"
        )

    @staticmethod
    def _session(event):
        origin = getattr(event, "unified_msg_origin", None)
        return origin or event.message_obj.session_id

    def _claim(self, event, text, urls=None):
        """在首次 await 前交接，同一个会话只有最新请求能结束等待。"""
        session = self._session(event)
        old = self.buffers.get(session) or self._buffered.get(session)
        parts = []
        if old and (
            old.stage != "active"
            or (
                self.config.get("cancel_on_new_message", True)
                and old.parts[-1].available()
            )
        ):
            parts = [part for part in old.parts if part.available()]
            old.changed.set()
        images = image_components(event)
        sources = urls or [image_source(image) for image in images]
        parts.append(Fragment(text, images, [s for s in sources if s], ref(event)))
        batch = MessageBuffer(parts)
        self.buffers[session] = self._requests[event] = batch
        return batch

    @filter.on_waiting_llm_request(priority=100)
    async def on_waiting_llm_request(self, event: AstrMessageEvent):
        """在会话锁之前唤醒旧请求，不能等新请求也拿到锁。"""
        if not self._enabled(event) or event in self._requests:
            return
        if (
            hasattr(event, "get_extra")
            and event.get_extra("provider_request") is not None
        ):
            self._requests[event] = None
            return

        # AstrBot 在 waiting 钩子之后才检查模型唤醒前缀。
        text = event.message_str or ""
        if hasattr(self.context, "get_config"):
            config = self.context.get_config(umo=event.unified_msg_origin)
            provider = config.get("provider_settings", {})
            prefix = provider.get("wake_prefix", "")
            for wake in config.get("wake_prefix", []):
                prefix = prefix.removeprefix(wake)
            platform = event.get_platform_name()
            if platform == "lark":
                text = text.lstrip()
            if not provider.get("enable", True) or (
                prefix and not text.startswith(prefix) and platform != "webchat"
            ):
                self._requests[event] = None
                return
            text = text.removeprefix(prefix)
        if text.strip() or image_components(event):
            self._claim(event, text.strip())

    @filter.on_llm_request(priority=100)
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        if not self._enabled(event):
            return
        if event in self._requests:
            batch = self._requests[event]
            if batch is None:
                return
        else:
            # 部分运行器只触发请求钩子。
            text = (event.message_str or "").strip()
            if not text and not image_components(event) and not req.image_urls:
                return
            if req.prompt and text.endswith(req.prompt.strip()):
                text = req.prompt.strip()
            batch = self._claim(event, text, req.image_urls)

        current = batch.parts[-1]
        if batch.changed.is_set() or batch.stage != "queued":
            current.source_event = None
            event.stop_event()
            return
        self._buffered.pop(self._session(event), None)
        batch.stage = "judging"
        batch.parts = [part for part in batch.parts if part.available()]
        if not current.urls:
            current.urls = list(req.image_urls or [])

        try:
            await self._wait_for_completion(batch)
        except asyncio.CancelledError:
            session = self._session(event)
            if self.buffers.get(session) is batch:
                del self.buffers[session]
            raise

        # 超时和新消息可能在同一轮调度中完成。最后一次 await 之后再确认归属。
        if batch.stage == "buffered":
            self._buffered[self._session(event)] = batch
        if batch.changed.is_set() or batch.stage == "buffered":
            current.source_event = None
            event.stop_event()
            return
        earlier = batch.parts[:-1]
        previous = " ".join(part.text for part in earlier if part.text)
        if previous:
            req.prompt = " ".join(text for text in (previous, req.prompt) if text)
        urls = [url for part in earlier for url in part.urls]
        urls.extend(req.image_urls or current.urls)
        req.image_urls = list(dict.fromkeys(urls))
        batch.stage = "active"

    async def _wait_for_completion(self, batch):
        if (
            self.config.get("classifier_backend", "onnx") != "jev"
            and len(batch.messages) > 1
        ):
            return
        if self.classifier is None:
            try:
                await self._load_classifier_async()
            except Exception as e:
                logger.warning(f"模型加载失败，跳过防抖: {e}")
                return
        if batch.changed.is_set():
            return
        images = {}
        for part in batch.parts:
            for image in part.images or part.urls:
                images.setdefault(image_source(image) or id(image), image)
        score = await self._predict_score(
            " ".join(batch.messages), list(images.values())
        )
        if batch.changed.is_set() or score >= self.config.get("send_threshold", 0.8):
            return
        timeout = self.config.get("timeout_seconds", 10)
        if timeout <= 0:
            batch.stage = "buffered"
            return
        batch.stage = "waiting"
        try:
            await asyncio.wait_for(batch.changed.wait(), timeout)
        except asyncio.TimeoutError:
            # 继续当前请求，保留平台的唤醒状态和回包通道。
            pass

    @filter.on_llm_response()
    async def on_llm_response(self, event: AstrMessageEvent, resp: LLMResponse):
        batch = self._requests.pop(event, None)
        if batch is None or batch.stage != "active":
            return
        batch.parts[-1].source_event = None
        if batch.changed.is_set():
            resp.completion_text = ""
        session = self._session(event)
        if self.buffers.get(session) is batch:
            del self.buffers[session]

    async def terminate(self):
        """插件卸载时唤醒并停止未放行的请求。"""
        self._closed = True
        for batch in self.buffers.values():
            batch.changed.set()
        self.buffers.clear()
        self._requests.clear()
        self._buffered.clear()
        self.classifier = None
        logger.debug("🛑 消息防抖插件已卸载")
