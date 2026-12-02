#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The order FlowManager makes node changes in.

A change asked for by the code entering a node is made right after that entry;
one asked for from anywhere else waits for the entry to finish.
"""

import asyncio
import contextvars
import unittest
from unittest.mock import MagicMock, Mock, PropertyMock

from pipecat.flows.actions import FunctionActionFrame
from pipecat.flows.exceptions import FlowError, FlowInitializationError
from pipecat.flows.manager import FlowManager
from pipecat.flows.types import NodeConfig
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIFlowNodeEnteredFrame
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import FlowPipeline, make_mock_worker, make_node


def go_to(node: NodeConfig, action_type: str = "function") -> dict:
    async def handler(action, flow_manager):
        await flow_manager.set_node_from_config(node)

    return {"type": action_type, "handler": handler}


class TestNodeChanges(unittest.IsolatedAsyncioTestCase):
    """Node changes on a mock worker that logs what is queued, in order."""

    async def asyncSetUp(self):
        self.log: list[str] = []
        self.entered: list[str] = []
        self.tasks: list[asyncio.Task] = []
        self.flow_manager = self.make_flow_manager()

    async def asyncTearDown(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def make_flow_manager(self) -> FlowManager:
        worker = make_mock_worker()
        reach_end = worker.queue_frame.side_effect

        async def queue_frame(frame: Frame):
            self.record(frame)
            if isinstance(frame, FunctionActionFrame):
                # A pipeline runs a function action in a task the entering code didn't start.
                task = asyncio.create_task(reach_end(frame), context=contextvars.Context())
                self.tasks.append(task)
            else:
                await reach_end(frame)

        async def queue_frames(frames: list[Frame]):
            for frame in frames:
                self.record(frame)

        def create_task(coroutine, name=None):
            task = asyncio.create_task(coroutine)
            self.tasks.append(task)
            return task

        worker.queue_frame.side_effect = queue_frame
        worker.queue_frames.side_effect = queue_frames
        worker.create_task = Mock(side_effect=create_task)
        aggregators = MagicMock()
        type(aggregators.assistant.return_value).has_function_calls_in_progress = PropertyMock(
            return_value=False
        )
        flow_manager = FlowManager(
            worker=worker, llm=OpenAILLMService(api_key="test-key"), context_aggregator=aggregators
        )

        @flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, entered):
            if flow_manager is self.flow_manager:
                self.entered.append(entered.node)

        return flow_manager

    def record(self, frame: Frame) -> None:
        if isinstance(frame, LLMMessagesAppendFrame):
            self.log.append(f"context {frame.messages[-1]['content']}")
        elif isinstance(frame, RTVIFlowNodeEnteredFrame):
            self.log.append(f"entered {frame.data.node}")
        elif isinstance(frame, TTSSpeakFrame):
            self.log.append(f"say {frame.text}")
        elif isinstance(frame, LLMRunFrame):
            self.log.append("run")

    def on_entering(self, node: str, ask) -> None:
        @self.flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, entered):
            if entered.node == node:
                await ask(flow_manager)

    async def initialize(self, node: NodeConfig) -> None:
        async with asyncio.timeout(1):
            await self.flow_manager.initialize(node)

    async def set_node(self, node: NodeConfig) -> None:
        async with asyncio.timeout(1):
            await self.flow_manager.set_node_from_config(node)

    async def run_tasks(self) -> None:
        async with asyncio.timeout(1):
            while pending := [task for task in self.tasks if not task.done()]:
                await asyncio.gather(*pending)

    async def test_pre_action_change_follows_the_entry_in_place_of_its_llm_run(self):
        await self.initialize(make_node("a", pre_actions=[go_to(make_node("b"), "go_b")]))

        self.assertEqual(self.flow_manager.current_node, "b")
        self.assertEqual(self.log, ["context a", "entered a", "context b", "entered b", "run"])

    async def test_on_node_entered_change_follows_the_entry(self):
        self.on_entering("a", lambda fm: fm.set_node_from_config(make_node("b")))

        await self.initialize(make_node("a", post_actions=[{"type": "tts_say", "text": "hi"}]))

        self.assertEqual(self.entered, ["a", "b"])
        self.assertEqual(
            self.log, ["context a", "entered a", "say hi", "context b", "entered b", "run"]
        )

    async def test_asking_during_an_entry_returns_before_the_change(self):
        seen = []

        async def ask(action, flow_manager):
            await flow_manager.set_node_from_config(make_node("b"))
            seen.append(flow_manager.current_node)

        await self.initialize(
            make_node(
                "a",
                pre_actions=[{"type": "ask", "handler": ask}],
                post_actions=[{"type": "function", "handler": ask}],
            )
        )

        self.assertEqual(seen, [None, "a"])
        self.assertEqual(self.entered, ["a", "b"])

    async def test_change_awaited_in_a_task_of_the_entering_code(self):
        async def gather(action, flow_manager):
            await asyncio.gather(flow_manager.set_node_from_config(make_node("b")))

        # What asyncio.wait_for() does on Python 3.11: await the change in a task.
        self.on_entering(
            "b",
            lambda fm: asyncio.wait_for(
                asyncio.ensure_future(fm.set_node_from_config(make_node("c"))), 1
            ),
        )

        await self.initialize(make_node("a", pre_actions=[{"type": "gather", "handler": gather}]))

        self.assertEqual(self.entered, ["a", "b", "c"])
        self.assertEqual(self.log.count("run"), 1)

    async def test_change_awaited_in_a_task_of_a_function_action(self):
        async def handler(action, flow_manager):
            await asyncio.create_task(flow_manager.set_node_from_config(make_node("b")))

        await self.initialize(
            make_node("a", pre_actions=[{"type": "function", "handler": handler}])
        )

        self.assertEqual(self.entered, ["a", "b"])
        self.assertEqual(self.log.count("run"), 1)

    async def test_last_change_asked_for_wins(self):
        self.on_entering("a", lambda fm: fm.set_node_from_config(make_node("chosen")))

        await self.initialize(make_node("a", pre_actions=[go_to(make_node("passed"), "go")]))

        self.assertEqual(self.entered, ["a", "chosen"])
        self.assertEqual(self.log.count("run"), 1)

    async def test_outside_change_waits_for_the_entry_and_its_post_actions(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def wait(action, flow_manager):
            started.set()
            await release.wait()

        await self.initialize(make_node("start"))
        self.log.clear()
        first = asyncio.create_task(
            self.flow_manager.set_node_from_config(
                make_node(
                    "first",
                    post_actions=[
                        {"type": "function", "handler": wait},
                        {"type": "tts_say", "text": "done"},
                    ],
                )
            )
        )
        async with asyncio.timeout(1):
            await started.wait()
        second = asyncio.create_task(self.flow_manager.set_node_from_config(make_node("second")))
        for _ in range(5):
            await asyncio.sleep(0)
        release.set()

        async with asyncio.timeout(1):
            await asyncio.gather(first, second)
        self.assertEqual(
            self.log,
            [
                "context first",
                "entered first",
                "run",
                "say done",
                "context second",
                "entered second",
                "run",
            ],
        )

    async def test_task_that_outlives_what_started_it_waits_for_the_next_entry(self):
        ask = asyncio.Event()

        async def later(flow_manager):
            await ask.wait()
            await flow_manager.set_node_from_config(make_node("late"))

        async def start_task(action, flow_manager):
            self.tasks.append(asyncio.create_task(later(flow_manager)))

        async def let_them_ask(action, flow_manager):
            ask.set()
            for _ in range(3):
                await asyncio.sleep(0)

        await self.initialize(
            make_node(
                "a",
                pre_actions=[{"type": "start", "handler": start_task}],
                post_actions=[{"type": "function", "handler": start_task}],
            )
        )
        await self.set_node(make_node("b", pre_actions=[{"type": "let", "handler": let_them_ask}]))
        async with asyncio.timeout(1):
            await asyncio.gather(*self.tasks)

        self.assertEqual(self.entered, ["a", "b", "late", "late"])
        self.assertEqual(self.log.count("run"), 4)

    async def test_deferred_function_action_changes_to_a_node_that_speaks(self):
        async def handler(action, flow_manager):
            await flow_manager.set_node_from_config(
                make_node("b", pre_actions=[{"type": "tts_say", "text": "moving on"}])
            )
            self.assertEqual(flow_manager.current_node, "a")

        await self.initialize(
            make_node(
                "a",
                respond_immediately=False,
                post_actions=[{"type": "function", "handler": handler}],
            )
        )
        async with asyncio.timeout(1):
            await self.flow_manager.worker.queue_frame(BotStoppedSpeakingFrame())
        await self.run_tasks()

        self.assertEqual(self.entered, ["a", "b"])
        self.assertEqual(self.log[-4:], ["say moving on", "context b", "entered b", "run"])

    async def test_cancelled_function_action_makes_no_change(self):
        asked = asyncio.Event()

        async def handler(action, flow_manager):
            await flow_manager.set_node_from_config(make_node("b"))
            asked.set()
            await asyncio.Event().wait()

        await self.initialize(
            make_node(
                "a",
                respond_immediately=False,
                post_actions=[{"type": "function", "handler": handler}],
            )
        )
        turn_over = asyncio.create_task(
            self.flow_manager.worker.queue_frame(BotStoppedSpeakingFrame())
        )
        async with asyncio.timeout(1):
            await asked.wait()
            self.tasks[-1].cancel()
            await asyncio.gather(self.tasks[-1], turn_over, return_exceptions=True)

        self.assertEqual(self.entered, ["a"])

    async def test_kept_change_that_fails_leaves_the_flow_at_the_node_entered(self):
        broken = make_node("broken", role_message="Hello {{ caller }}")
        self.on_entering("a", lambda fm: fm.set_node_from_config(broken))

        with self.assertRaises(FlowInitializationError):
            await self.initialize(make_node("a"))

        self.assertTrue(self.flow_manager._initialized)
        self.assertEqual(self.flow_manager.current_node, "a")
        self.assertEqual(self.log, ["context a", "entered a", "run"])
        await self.set_node(make_node("b"))
        self.assertEqual(self.entered, ["a", "b"])

    async def test_failed_initial_node_leaves_the_manager_uninitialized(self):
        async def fail(action, flow_manager):
            await flow_manager.set_node_from_config(make_node("b"))
            raise RuntimeError("failed")

        with self.assertRaises(FlowInitializationError):
            await self.initialize(make_node("a", pre_actions=[{"type": "fail", "handler": fail}]))

        self.assertFalse(self.flow_manager._initialized)
        self.assertEqual(self.entered, [])

    async def test_code_entering_a_node_can_enter_another_managers(self):
        other = self.make_flow_manager()

        @other.event_handler("on_node_entered")
        async def on_other_entered(flow_manager, entered):
            # Inside both managers' entries: each keeps its own changes.
            await self.flow_manager.set_node_from_config(make_node("b"))

        async def enter_other(action, flow_manager):
            await other.initialize(make_node("other"))

        await self.initialize(
            make_node("a", pre_actions=[{"type": "enter", "handler": enter_other}])
        )

        self.assertEqual(other.current_node, "other")
        self.assertEqual(self.entered, ["a", "b"])

    async def test_another_managers_function_action_entered_inside_this_managers_entry(self):
        other = self.make_flow_manager()

        async def steer_this_manager(action, flow_manager):
            await self.flow_manager.set_node_from_config(make_node("b"))

        async def enter_other(action, flow_manager):
            await other.initialize(
                make_node(
                    "other", pre_actions=[{"type": "function", "handler": steer_this_manager}]
                )
            )

        await self.initialize(
            make_node("a", pre_actions=[{"type": "enter", "handler": enter_other}])
        )

        self.assertEqual(other.current_node, "other")
        self.assertEqual(self.entered, ["a", "b"])

    async def test_loop_of_nodes_passed_through_fails(self):
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0)

        seen = []

        async def note_ticks(flow_manager):
            seen.append(ticks)

        self.on_entering("loop", note_ticks)
        loop = make_node("loop")
        loop["pre_actions"] = [go_to(loop, "again")]
        self.tasks.append(asyncio.create_task(tick()))

        with self.assertRaisesRegex(FlowInitializationError, "32 nodes in a row"):
            await self.initialize(loop)

        self.assertEqual(self.flow_manager.current_node, "loop")
        self.assertEqual(self.log[-1:], ["run"])
        # Other tasks ran between the nodes.
        self.assertEqual(len(set(seen)), 32)


class Speaker(FrameProcessor):
    """Holds each TTSSpeakFrame, as a TTS service does while it speaks."""

    def __init__(self):
        super().__init__()
        self.speaking = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSSpeakFrame):
            self.speaking.set()
            await asyncio.sleep(10)
        await self.push_frame(frame, direction)


class TestNodeChangesOnAPipeline(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.speaker = Speaker()
        self.pipeline = FlowPipeline(tts=self.speaker)
        self.flow_manager = self.pipeline.flow_manager
        await self.pipeline.start()

    async def asyncTearDown(self):
        await self.pipeline.stop()

    async def test_change_asked_for_by_a_function_action_that_raises(self):
        async def handler(action, flow_manager):
            await flow_manager.set_node_from_config(make_node("b"))
            raise RuntimeError("failed")

        async with asyncio.timeout(2):
            await self.flow_manager.initialize(
                make_node("a", post_actions=[{"type": "function", "handler": handler}])
            )
            await self.flow_manager.set_node_from_config(make_node("c"))

        self.assertEqual(self.pipeline.entered, ["a", "b", "c"])

    async def test_change_after_an_entry_whose_speech_is_interrupted(self):
        async with asyncio.timeout(2):
            await self.flow_manager.initialize()
        first = asyncio.create_task(
            self.flow_manager.set_node_from_config(
                make_node("a", pre_actions=[{"type": "tts_say", "text": "One moment"}])
            )
        )
        async with asyncio.timeout(2):
            await self.speaker.speaking.wait()
            await self.pipeline.worker.queue_frame(InterruptionFrame())
            await first
            await self.flow_manager.set_node_from_config(make_node("b"))

        self.assertEqual(self.pipeline.entered, ["a", "b"])

    async def test_change_a_function_action_asked_for_ends_with_the_pipeline(self):
        entering, cancelled = asyncio.Event(), asyncio.Event()

        async def wait(action, flow_manager):
            entering.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        waits = make_node("b", pre_actions=[{"type": "wait", "handler": wait}])
        async with asyncio.timeout(2):
            await self.flow_manager.initialize(
                make_node("a", respond_immediately=False, post_actions=[go_to(waits)])
            )
            await self.pipeline.worker.queue_frame(BotStoppedSpeakingFrame())
            await entering.wait()
            await self.pipeline.stop()

        self.assertTrue(cancelled.is_set())


if __name__ == "__main__":
    unittest.main()
