import asyncio
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch


def load_plugin():
    modules = {
        name: types.ModuleType(name)
        for name in [
            "astrbot",
            "astrbot.api",
            "astrbot.api.star",
            "astrbot.api.event",
            "astrbot.api.provider",
        ]
    }
    api = modules["astrbot.api"]
    api.logger = types.SimpleNamespace(
        **{name: lambda *_a, **_k: None for name in ["debug", "warning", "error"]}
    )
    api.AstrBotConfig = dict
    star = modules["astrbot.api.star"]

    class Star:
        def __init__(self, context):
            self.context = context

    star.Star = Star
    star.Context = object
    star.StarTools = types.SimpleNamespace(
        get_data_dir=lambda: Path(tempfile.gettempdir())
    )
    event = modules["astrbot.api.event"]
    event.AstrMessageEvent = object
    event.filter = types.SimpleNamespace(
        **{
            name: lambda *_a, **_k: lambda func: func
            for name in [
                "on_astrbot_loaded",
                "on_waiting_llm_request",
                "on_llm_request",
                "on_llm_response",
            ]
        }
    )
    modules["astrbot.api.provider"].ProviderRequest = object
    modules["astrbot.api.provider"].LLMResponse = object
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "debounce_test_module", root / "main.py", submodule_search_locations=[str(root)]
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


debounce = load_plugin()


class Event:
    def __init__(self, text, message_id="1"):
        self.message_str = text
        self.message_obj = types.SimpleNamespace(
            session_id="test", message_id=message_id
        )
        self.stopped = False

    def is_private_chat(self):
        return True

    def is_stopped(self):
        return self.stopped

    def stop_event(self):
        self.stopped = True


class JevDebounceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.plugin = debounce.DebouncePlugin(
            None, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        await self.plugin._load_classifier_async()

    async def asyncTearDown(self):
        await self.plugin.terminate()

    async def submit(self, text, message_id, images=None):
        event = Event(text, message_id)
        event.message_obj.message = images or []
        request = types.SimpleNamespace(prompt=text, image_urls=[])
        await self.plugin.on_waiting_llm_request(event)
        await self.plugin.on_llm_request(event, request)
        return event, request

    async def test_jev_loading_does_not_load_or_download_onnx(self):
        self.plugin.classifier = None
        self.plugin._download_model_from_modelscope = AsyncMock(
            side_effect=AssertionError
        )
        with patch.dict(
            sys.modules,
            {
                name: None
                for name in ["onnxruntime", "transformers", "numpy", "modelscope"]
            },
        ):
            await self.plugin._load_classifier_async()
        self.assertIsInstance(self.plugin.classifier, debounce.JevSentenceClassifier)
        self.plugin._download_model_from_modelscope.assert_not_called()

    async def test_incomplete_fragments_keep_merging_until_complete(self):
        client = self.plugin.classifier.client
        client.evaluate = AsyncMock(
            side_effect=[
                {"complete": {"noul": 0.1}},
                {"complete": {"noul": 0.2}},
                {"complete": {"noul": 0.95}},
            ]
        )
        first, _ = await self.submit("如果明天", "1")
        second, _ = await self.submit("不下雨", "2")
        third, request = await self.submit("我们去爬山吧", "3")
        self.assertTrue(first.stopped)
        self.assertTrue(second.stopped)
        self.assertFalse(third.stopped)
        self.assertEqual(request.prompt, "如果明天 不下雨 我们去爬山吧")
        self.assertEqual(client.evaluate.await_count, 3)
        state, questions = client.evaluate.call_args.args
        self.assertEqual(state["message"], request.prompt)
        self.assertEqual(questions["complete"]["type"], "noul")
        await self.plugin.on_llm_response(
            third, types.SimpleNamespace(completion_text="好")
        )
        self.assertFalse(self.plugin.buffers)

    async def test_failure_submits_all_buffered_messages(self):
        self.plugin.classifier.client.evaluate = AsyncMock(
            side_effect=[{"complete": {"noul": 0.1}}, ValueError("JEV unavailable")]
        )
        await self.submit("如果", "1")
        event, request = await self.submit("下雨", "2")
        self.assertFalse(event.stopped)
        self.assertEqual(request.prompt, "如果 下雨")

    async def test_new_message_during_remote_judgment_defers_old_request(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_judgment(_text):
            started.set()
            await release.wait()
            return 0.99, 0.99

        self.plugin.classifier.predict = slow_judgment
        first_task = asyncio.create_task(self.submit("如果明天", "1"))
        await asyncio.wait_for(started.wait(), 2)
        second = Event("不下雨我们去爬山", "2")
        await self.plugin.on_waiting_llm_request(second)
        release.set()
        first, _ = await first_task
        self.assertTrue(first.stopped)
        request = types.SimpleNamespace(prompt=second.message_str, image_urls=[])
        await self.plugin.on_llm_request(second, request)
        self.assertFalse(second.stopped)
        self.assertEqual(request.prompt, "如果明天 不下雨我们去爬山")

    async def start_waiting(self, text, message_id):
        self.plugin.config["timeout_seconds"] = 10
        started = asyncio.Event()

        async def incomplete(_text):
            started.set()
            return 0.1, 0.1

        self.plugin.classifier.predict = incomplete
        task = asyncio.create_task(self.submit(text, message_id))
        await asyncio.wait_for(started.wait(), 2)
        self.assertFalse(task.done())
        return task

    async def test_new_arrival_wakes_waiter_before_acquiring_session_lock(self):
        first = await self.start_waiting("如果明天", "1")
        second = Event("天气晴朗", "2")
        third = Event("就去远足", "3")
        await self.plugin.on_waiting_llm_request(second)
        await self.plugin.on_waiting_llm_request(third)
        # Neither queued request can enter until the first one releases the lock.
        old, _ = await asyncio.wait_for(first, 2)
        self.assertTrue(old.stopped)
        self.plugin.classifier.predict = AsyncMock(return_value=(1, 1))
        request = types.SimpleNamespace(prompt=third.message_str, image_urls=[])
        await self.plugin.on_llm_request(third, request)
        await self.plugin.on_llm_request(
            second, types.SimpleNamespace(prompt=second.message_str, image_urls=[])
        )
        self.assertTrue(second.stopped)
        self.assertFalse(third.stopped)
        self.assertEqual(request.prompt, "如果明天 天气晴朗 就去远足")

    async def test_arrival_at_timeout_cannot_submit_both_requests(self):
        self.plugin.config.update(timeout_seconds=10, classifier_backend="onnx")
        self.plugin.classifier.predict = AsyncMock(return_value=(0.1, 0.1))
        second = Event("请补充说明", "2")

        arrived = asyncio.Event()

        async def timeout_with_arrival(waiter, timeout):
            waiter.close()
            arrived.set()
            await self.plugin.on_waiting_llm_request(second)
            raise asyncio.TimeoutError

        with patch.object(asyncio, "wait_for", timeout_with_arrival):
            first, _ = await self.submit("还有疑问", "1")
        self.assertTrue(arrived.is_set())
        self.assertTrue(first.stopped)
        request = types.SimpleNamespace(prompt=second.message_str, image_urls=[])
        await self.plugin.on_llm_request(second, request)
        self.assertFalse(second.stopped)
        self.assertEqual(request.prompt, "还有疑问 请补充说明")
        self.plugin.classifier.predict.assert_awaited_once()

    async def test_bad_probability_falls_back_to_submission(self):
        self.plugin.classifier.client.evaluate = AsyncMock(
            return_value={"complete": {"noul": True}}
        )
        event, _ = await self.submit("hello", "1")
        self.assertFalse(event.stopped)

    async def test_pure_picture_is_judged_and_forwarded(self):
        picture = types.SimpleNamespace(type="Image", file="base64://first")
        client = self.plugin.classifier.client
        client.evaluate = AsyncMock(return_value={"complete": {"noul": 0.99}})
        event, request = await self.submit("", "1", [picture])
        self.assertFalse(event.stopped)
        self.assertEqual(request.image_urls, [picture.file])
        self.assertEqual(client.evaluate.call_args.kwargs["images"], [picture])

    async def test_images_from_all_fragments_reach_judge_and_reply(self):
        first = types.SimpleNamespace(type="Image", file="base64://first")
        second = types.SimpleNamespace(type="Image", file="base64://second")
        client = self.plugin.classifier.client
        client.evaluate = AsyncMock(
            side_effect=[
                {"complete": {"noul": 0.1}},
                {"complete": {"noul": 0.1}},
                {"complete": {"noul": 0.99}},
            ]
        )
        await self.submit("比较这两张图", "1", [first])
        await self.submit("", "2", [second])
        event, request = await self.submit("有什么不同？", "3")
        self.assertFalse(event.stopped)
        self.assertEqual(request.prompt, "比较这两张图 有什么不同？")
        self.assertEqual(request.image_urls, [first.file, second.file])
        self.assertEqual(client.evaluate.call_args.kwargs["images"], [first, second])
        await self.plugin.on_llm_response(
            event, types.SimpleNamespace(completion_text="不同")
        )
        self.assertFalse(self.plugin.buffers)

    async def test_picture_service_failure_preserves_images(self):
        picture = types.SimpleNamespace(type="Image", file="base64://first")
        self.plugin.classifier.client.evaluate = AsyncMock(
            side_effect=ValueError("HTTP 400")
        )
        event, request = await self.submit("这张图是什么？", "1", [picture])
        self.assertFalse(event.stopped)
        self.assertEqual(request.image_urls, [picture.file])

    async def test_timeout_keeps_earlier_pictures_when_last_event_is_text(self):
        picture = types.SimpleNamespace(type="Image", file="base64://first")
        self.plugin.classifier.client.evaluate = AsyncMock(
            return_value={"complete": {"noul": 0.1}}
        )
        await self.submit("看这张图", "1", [picture])
        self.plugin.config["timeout_seconds"] = 0.01
        event, request = await self.submit("我想知道", "2")
        self.assertFalse(event.stopped)
        self.assertEqual(request.prompt, "看这张图 我想知道")
        self.assertEqual(request.image_urls, [picture.file])

    async def test_timeout_continues_original_request_until_response(self):
        self.plugin.config.update(timeout_seconds=0.01, classifier_backend="onnx")
        self.plugin.classifier.predict = AsyncMock(return_value=(0.1, 0.1))
        event = Event("如果明天")
        request = types.SimpleNamespace(prompt="模板 如果明天", image_urls=[])
        await self.plugin.on_waiting_llm_request(event)
        await self.plugin.on_llm_request(event, request)
        self.assertFalse(event.stopped)
        self.assertEqual(request.prompt, "模板 如果明天")
        self.assertEqual(self.plugin.buffers["test"].messages, ["如果明天"])
        response = types.SimpleNamespace(completion_text="请继续")
        await self.plugin.on_llm_response(event, response)
        self.assertEqual(response.completion_text, "请继续")
        self.assertFalse(self.plugin.buffers)

    async def test_old_response_before_new_request_retains_text(self):
        self.plugin.classifier.predict = AsyncMock(return_value=(1, 1))
        first, _ = await self.submit("周末行程", "1")
        second = Event("需要调整", "2")
        await self.plugin.on_waiting_llm_request(second)
        old = types.SimpleNamespace(completion_text="旧回复")
        await self.plugin.on_llm_response(first, old)
        self.assertEqual(old.completion_text, "")
        request = types.SimpleNamespace(prompt="模板 需要调整", image_urls=[])
        await self.plugin.on_llm_request(second, request)
        self.assertEqual(request.prompt, "周末行程 模板 需要调整")
        self.assertFalse(second.stopped)

    async def test_late_response_only_suppresses_superseded_request(self):
        self.plugin.config.update(cancel_on_new_message=True, timeout_seconds=0.01)
        self.plugin.classifier.predict = AsyncMock(return_value=(0.1, 0.1))
        first, _ = await self.submit("周末行程", "1")
        self.assertFalse(first.stopped)
        self.plugin.classifier.predict = AsyncMock(return_value=(1, 1))
        second, request = await self.submit("需要调整", "2")
        self.assertEqual(request.prompt, "周末行程 需要调整")
        new = types.SimpleNamespace(completion_text="新回复")
        old = types.SimpleNamespace(completion_text="旧回复")
        await self.plugin.on_llm_response(second, new)
        await self.plugin.on_llm_response(first, old)
        self.assertEqual((new.completion_text, old.completion_text), ("新回复", ""))
        self.assertFalse(self.plugin.buffers)

    async def test_cancel_disabled_keeps_active_requests_independent(self):
        self.plugin.config["cancel_on_new_message"] = False
        self.plugin.classifier.predict = AsyncMock(return_value=(1, 1))
        first, _ = await self.submit("周末行程", "1")
        second, request = await self.submit("下周计划", "2")
        self.assertEqual(request.prompt, "下周计划")
        old = types.SimpleNamespace(completion_text="旧回复")
        new = types.SimpleNamespace(completion_text="新回复")
        await self.plugin.on_llm_response(first, old)
        self.assertEqual(self.plugin.buffers["test"].messages, ["下周计划"])
        await self.plugin.on_llm_response(second, new)
        self.assertEqual((old.completion_text, new.completion_text), ("旧回复", "新回复"))
        self.assertFalse(self.plugin.buffers)

    async def test_disabled_plugin_does_not_call_jev(self):
        self.plugin.config["enabled"] = False
        self.plugin.classifier.predict = AsyncMock()
        await self.submit("hello", "1")
        self.plugin.classifier.predict.assert_not_awaited()

    async def test_unload_stops_waiter(self):
        task = await self.start_waiting("如果明天", "1")
        await self.plugin.terminate()
        event, _ = await asyncio.wait_for(task, 2)
        self.assertTrue(event.stopped)
        self.assertFalse(self.plugin.buffers)

    async def test_cancelling_wait_does_not_reuse_abandoned_text(self):
        task = await self.start_waiting("已经取消", "1")
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.plugin.classifier.predict = AsyncMock(return_value=(1, 1))
        _, request = await self.submit("独立问题", "2")
        self.assertEqual(request.prompt, "独立问题")

    async def test_messages_stopped_by_other_hooks_are_not_merged(self):
        self.plugin.classifier.predict = AsyncMock(return_value=(1, 1))
        blocked = Event("未通过的输入", "1")
        blocked.message_obj.message = [
            types.SimpleNamespace(type="Image", file="base64://blocked")
        ]
        await self.plugin.on_waiting_llm_request(blocked)
        blocked.stop_event()
        active, request = await self.submit("独立问题", "2")
        self.assertEqual(request.prompt, "独立问题")
        self.assertFalse(request.image_urls)
        self.plugin.classifier.predict.assert_awaited_once_with("独立问题")
        # A later request hook can still reject the active event.
        active.stop_event()
        _, request = await self.submit("另一问题", "3")
        self.assertEqual(request.prompt, "另一问题")

    async def test_request_only_runner_keeps_prepared_images(self):
        self.plugin.classifier.predict = AsyncMock(side_effect=[(0.1, 0.1), (1, 1)])
        first = Event("请比较", "1")
        first.message_obj.message = [
            types.SimpleNamespace(type="Image", file="original.png")
        ]
        await self.plugin.on_llm_request(
            first, types.SimpleNamespace(prompt="请比较", image_urls=["base64://ready"])
        )
        self.assertTrue(first.stopped)
        second = Event("这组图片", "2")
        request = types.SimpleNamespace(prompt=second.message_str, image_urls=[])
        await self.plugin.on_llm_request(second, request)
        self.assertFalse(second.stopped)
        self.assertEqual(request.prompt, "请比较 这组图片")
        self.assertEqual(request.image_urls, ["base64://ready"])

    async def test_unqualified_arrival_does_not_cancel_active_reply(self):
        self.plugin.classifier.predict = AsyncMock(return_value=(1, 1))
        first, _ = await self.submit("周末行程", "1")
        self.plugin.context = types.SimpleNamespace(
            get_config=lambda **_: {"provider_settings": {"wake_prefix": "ask "}}
        )
        other = Event("普通消息", "2")
        other.unified_msg_origin = "test"
        other.get_platform_name = lambda: "test"
        await self.plugin.on_waiting_llm_request(other)
        reply = types.SimpleNamespace(completion_text="行程如下")
        await self.plugin.on_llm_response(first, reply)
        self.assertEqual(reply.completion_text, "行程如下")
        self.assertFalse(self.plugin.buffers)

    async def test_equal_message_ids_in_different_origins_are_independent(self):
        self.plugin.classifier.predict = AsyncMock(return_value=(1, 1))
        events = [Event("第一段"), Event("第二段")]
        for index, event in enumerate(events):
            event.unified_msg_origin = f"platform-{index}:FriendMessage:test"
            await self.plugin.on_waiting_llm_request(event)
        for event in events:
            request = types.SimpleNamespace(prompt=event.message_str, image_urls=[])
            await self.plugin.on_llm_request(event, request)
            self.assertFalse(event.stopped)
            self.assertEqual(request.prompt, event.message_str)
