#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A node's on_enter and on_leave hooks."""

import asyncio
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock

from jsonschema import Draft202012Validator
from loguru import logger
from pydantic import ValidationError

import pipecat.flows
from pipecat.flows import (
    Flow,
    FlowConfig,
    FlowError,
    FlowManager,
    FlowNode,
    FlowReferenceError,
    NodeConfig,
    NodeData,
)
from pipecat.frames.frames import (
    Frame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    LLMSetToolsFrame,
    TTSSpeakFrame,
)
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import FlowPipeline, make_mock_worker, make_node


class Quote(NodeData):
    supplier: str


class TestHooks(unittest.IsolatedAsyncioTestCase):
    """Hooks on a mock worker that logs what is queued, in order."""

    async def asyncSetUp(self):
        self.log: list[str] = []
        worker = make_mock_worker()
        reach_end = worker.queue_frame.side_effect

        async def queue_frame(frame: Frame):
            self.record(frame)
            await reach_end(frame)

        async def queue_frames(frames: list[Frame]):
            for frame in frames:
                self.record(frame)

        worker.queue_frame.side_effect = queue_frame
        worker.queue_frames.side_effect = queue_frames
        aggregators = MagicMock()
        type(aggregators.assistant.return_value).has_function_calls_in_progress = PropertyMock(
            return_value=False
        )
        self.flow_manager = FlowManager(
            worker=worker, llm=OpenAILLMService(api_key="test-key"), context_aggregator=aggregators
        )

        @self.flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, entered):
            self.log.append(f"entered {entered.node}")

    def record(self, frame: Frame) -> None:
        if isinstance(frame, LLMMessagesAppendFrame):
            self.log.append(f"context {frame.messages[-1]['content']}")
        elif isinstance(frame, LLMSetToolsFrame):
            self.log.append("tools")
        elif isinstance(frame, TTSSpeakFrame):
            self.log.append(f"say {frame.text}")
        elif isinstance(frame, LLMRunFrame):
            self.log.append("run")

    def hook(self, label: str):
        async def hook(flow_manager, node: FlowNode):
            self.log.append(f"{label} {node.name}")

        return hook

    async def set_node(self, node: NodeConfig) -> None:
        async with asyncio.timeout(1):
            if self.flow_manager.initialized:
                await self.flow_manager.set_node_from_config(node)
            else:
                await self.flow_manager.initialize(node)

    async def test_hooks_run_around_the_entry(self):
        await self.set_node(make_node("a", on_leave=[self.hook("leave")]))
        self.log.clear()

        b = make_node(
            "b",
            pre_actions=[{"type": "tts_say", "text": "hi"}],
            on_enter=[self.hook("enter"), self.hook("enter again")],
        )
        await self.set_node(b)

        self.assertEqual(
            self.log,
            [
                "leave a",
                "say hi",
                "context b",
                "tools",
                "enter b",
                "enter again b",
                "entered b",
                "run",
            ],
        )

    async def test_hooks_are_handed_their_node(self):
        seen: list = []

        async def arrive(flow_manager, node: FlowNode, quote: Quote, tries: int = 2):
            seen.append((node, node.parent, quote.supplier, tries, flow_manager.current_node))

        async def depart(flow_manager, node: FlowNode):
            seen.append((node, flow_manager.current_node))

        a = make_node(
            "a", data={"supplier": "acme"}, parent="p", on_enter=[arrive], on_leave=[depart]
        )
        await self.set_node(a)
        await self.set_node(a)

        entered, left, entered_again = seen
        self.assertEqual(entered[1:], ("p", "acme", 2, "a"))
        self.assertIs(left[0], entered[0])
        self.assertEqual(left[1], "a")
        self.assertEqual(entered_again[0].name, "a")
        self.assertIsNot(entered_again[0], entered[0])

    async def test_a_failing_hook_is_logged_and_the_entry_carries_on(self):
        async def broken(flow_manager):
            raise RuntimeError("boom")

        errors: list[str] = []
        sink = logger.add(lambda m: errors.append(m.record["message"]), level="ERROR")
        try:
            await self.set_node(make_node("a", on_enter=[broken, self.hook("enter")]))
        finally:
            logger.remove(sink)

        self.assertEqual(self.flow_manager.current_node, "a")
        self.assertEqual(self.log[-3:], ["enter a", "entered a", "run"])
        self.assertTrue(any("on_enter hook 'broken' failed: boom" in e for e in errors), errors)

    async def test_a_change_asked_for_on_enter_passes_the_node_through(self):
        async def move_on(flow_manager):
            await flow_manager.set_node_from_config(make_node("b"))
            self.log.append(f"asked at {flow_manager.current_node}")

        await self.set_node(make_node("a", on_enter=[move_on]))

        self.assertEqual(self.flow_manager.current_node, "b")
        self.assertEqual(
            self.log,
            [
                "context a",
                "tools",
                "asked at a",
                "entered a",
                "context b",
                "tools",
                "entered b",
                "run",
            ],
        )

    async def test_on_leave_runs_only_once_the_next_node_can_be_entered(self):
        await self.set_node(make_node("a", on_leave=[self.hook("leave")]))

        with self.assertRaises(FlowError):
            await self.set_node(make_node("b", pre_actions=[{"type": "unregistered"}]))
        self.assertNotIn("leave a", self.log)

        async def fails(action, flow_manager):
            raise RuntimeError("no")

        with self.assertRaises(FlowError):
            await self.set_node(make_node("b", pre_actions=[{"type": "fails", "handler": fails}]))
        await self.set_node(make_node("c"))

        # A failed entry leaves the flow at the node, which runs on_leave again as it does leave.
        self.assertEqual(self.flow_manager.current_node, "c")
        self.assertEqual(self.log.count("leave a"), 2)

    async def test_a_hook_the_llm_would_have_to_fill_in_is_refused(self):
        async def needs_a_reason(flow_manager, reason: str):
            pass

        await self.set_node(make_node("a", on_leave=[self.hook("leave")]))
        with self.assertRaises(FlowError) as cm:
            await self.set_node(make_node("b", on_enter=[needs_a_reason]))

        self.assertIn("'reason'", str(cm.exception))
        self.assertEqual(self.flow_manager.current_node, "a")
        self.assertNotIn("leave a", self.log)


async def arrive(flow_manager, node: FlowNode):
    flow_manager.state.setdefault("log", []).append(f"enter {node.name}")


async def depart(flow_manager, node: FlowNode):
    flow_manager.state.setdefault("log", []).append(f"leave {node.name}")


async def go(flow_manager):
    """Go on."""


async def done(flow_manager):
    """Finish."""


def flow_config(**nodes: dict) -> FlowConfig:
    return FlowConfig.model_validate(
        {
            "initial_node": next(iter(nodes)),
            "nodes": {
                name: {"task_messages": [{"role": "developer", "content": name}], **fields}
                for name, fields in nodes.items()
            },
        }
    )


HANDLERS = {"arrive": arrive, "depart": depart, "go": go, "done": done}


class TestFlow(unittest.TestCase):
    def test_hooks_reach_the_node_config(self):
        flow = Flow(
            flow_config(a={"on_enter": ["arrive"], "on_leave": ["depart"]}), handlers=HANDLERS
        )
        self.assertEqual(flow.node("a")["on_enter"], [arrive])
        self.assertEqual(flow.node("a")["on_leave"], [depart])
        self.assertNotIn("on_enter", Flow(flow_config(a={}), handlers=HANDLERS).node("a"))

    def test_hooks_that_cannot_run_are_reported(self):
        async def needs_a_reason(flow_manager, reason: str):
            pass

        def not_async(flow_manager):
            pass

        async def reads_a_quote(flow_manager, quote: Quote):
            pass

        handlers = {
            **HANDLERS,
            "needs_a_reason": needs_a_reason,
            "not_async": not_async,
            "reads_a_quote": reads_a_quote,
        }
        cfg = flow_config(
            a={"on_enter": ["missing", "needs_a_reason"], "on_leave": ["not_async"]},
            b={"on_enter": ["reads_a_quote"], "data": {"supplier": 1}},
        )
        with self.assertRaises(FlowReferenceError) as cm:
            Flow(cfg, handlers=handlers)
        problems = [(p.code, p.node, p.function) for p in cm.exception.problems]
        self.assertEqual(
            problems,
            [
                ("missing_handler", "a", None),
                ("invalid_hook", "a", None),
                ("invalid_hook", "a", None),
                ("invalid_node_data", "b", None),
            ],
        )
        self.assertIn("on_enter references hook 'missing'", cm.exception.problems[0].message)
        self.assertIn("'reason'", cm.exception.problems[1].message)

    def test_a_node_that_runs_a_flow_takes_no_hooks(self):
        schema = json.loads(
            (Path(pipecat.flows.__file__).parent / "flow_config.schema.json").read_text("utf-8")
        )
        for key in ("on_enter", "on_leave"):
            data = {
                "initial_node": "a",
                "nodes": {"a": {"flow": "sub", key: ["arrive"]}},
                "flows": {
                    "sub": {
                        "initial_node": "x",
                        "nodes": {"x": {"task_messages": [{"role": "developer", "content": "x"}]}},
                    }
                },
            }
            with self.assertRaises(ValidationError):
                FlowConfig.model_validate(data)
            self.assertFalse(Draft202012Validator(schema).is_valid(data), key)


class TestCall(unittest.IsolatedAsyncioTestCase):
    async def test_a_node_an_on_enter_hook_moves_on_from_gets_no_llm_run(self):
        async def arrive_and_move_on(flow_manager, node: FlowNode):
            await arrive(flow_manager, node)
            await flow_manager.set_node_from_config(flow.node("c"))

        cfg = flow_config(
            a={"functions": [{"name": "go", "transition_to": "b"}], "on_leave": ["depart"]},
            b={"on_enter": ["arrive_and_move_on"], "on_leave": ["depart"]},
            c={"functions": [{"name": "done"}], "on_enter": ["arrive"]},
        )
        flow = Flow(cfg, handlers={**HANDLERS, "arrive_and_move_on": arrive_and_move_on})
        pipeline = FlowPipeline()
        await pipeline.start()
        try:
            await asyncio.wait_for(pipeline.flow_manager.initialize(flow.initial_node), 2.0)
            await pipeline.until(lambda: len(pipeline.llm.runs) == 1)

            await pipeline.user_says("go", ["go"])
            await pipeline.until(lambda: pipeline.entered == ["a", "b", "c"])
            await pipeline.until(lambda: len(pipeline.llm.runs) == 3)
            await pipeline.settle()
        finally:
            await pipeline.stop()

        # The LLM runs at a, on entry and for the user, then at c only.
        self.assertEqual(pipeline.llm.runs, [["go"], ["go"], ["done"]])
        self.assertEqual(
            pipeline.flow_manager.state["log"], ["leave a", "enter b", "leave b", "enter c"]
        )


if __name__ == "__main__":
    unittest.main()
