#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Moving a running FlowManager to another Flow with set_flow()."""

import asyncio
import unittest
from unittest.mock import MagicMock, PropertyMock

from loguru import logger

from pipecat.flows import (
    Flow,
    FlowConfig,
    FlowError,
    FlowInitializationError,
    FlowManager,
    FlowNode,
    FlowTransitionError,
    NodeConfig,
    flows_tool_options,
)
from pipecat.frames.frames import Frame, LLMRunFrame
from pipecat.processors.frameworks.rtvi.frames import RTVIFlowNodeEnteredFrame
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import (
    FlowPipeline,
    get_advertised_tool_handlers,
    make_function,
    make_mock_worker,
    make_node,
)


def prompt(text: str, **fields) -> dict:
    return {"task_messages": [{"role": "developer", "content": text}], **fields}


async def where(flow_manager):
    """Say where the call is."""
    return {"node": flow_manager.current_node}


def make_flows(handlers: dict, first: dict | None = None, second: dict | None = None):
    """Two flows, each with a global function of its own, plus the nodes given."""
    first_config = {
        "id": "first",
        "initial_node": "start",
        "nodes": {
            "start": prompt(
                "start",
                on_enter=["remember"],
                exits={"ready": {"transition_to": "middle", "later": True}},
            ),
            "middle": prompt("middle"),
            **(first or {}),
        },
        "global_functions": [{"name": "where"}],
    }
    second_config = {
        "id": "second",
        "inputs": ["caller"],
        "initial_node": "hello",
        "nodes": {
            "hello": prompt("Hello {{ caller }}."),
            "other": prompt("other"),
            **(second or {}),
        },
        "global_functions": [{"name": "where_else"}],
    }
    handlers = {"where": where, "where_else": where, **handlers}
    return (
        Flow(FlowConfig.model_validate(first_config), handlers=handlers),
        Flow(FlowConfig.model_validate(second_config), handlers=handlers),
    )


class TestSetFlow(unittest.IsolatedAsyncioTestCase):
    """set_flow() on a mock worker that logs the nodes entered and the LLM runs, in order."""

    async def asyncSetUp(self):
        self.log: list[str] = []
        self.handed: list[FlowNode] = []
        self.warnings: list[str] = []
        sink = logger.add(lambda m: self.warnings.append(m.record["message"]), level="WARNING")
        self.addCleanup(logger.remove, sink)

        self.worker = make_mock_worker()
        reach_end = self.worker.queue_frame.side_effect

        async def queue_frame(frame: Frame):
            self.record(frame)
            await reach_end(frame)

        async def queue_frames(frames: list[Frame]):
            for frame in frames:
                self.record(frame)

        self.worker.queue_frame.side_effect = queue_frame
        self.worker.queue_frames.side_effect = queue_frames
        self.aggregators = MagicMock()
        type(self.aggregators.assistant.return_value).has_function_calls_in_progress = PropertyMock(
            return_value=False
        )

        async def remember(flow_manager, node: FlowNode):
            self.handed.append(node)

        self.handlers = {"remember": remember}

    def record(self, frame: Frame) -> None:
        if isinstance(frame, RTVIFlowNodeEnteredFrame):
            self.log.append(f"entered {frame.data.node}")
        elif isinstance(frame, LLMRunFrame):
            self.log.append("run")

    def manager(self, **kwargs) -> FlowManager:
        self.flow_manager = FlowManager(
            worker=self.worker,
            llm=OpenAILLMService(api_key="test-key"),
            context_aggregator=self.aggregators,
            **kwargs,
        )
        return self.flow_manager

    async def start(self, flow: Flow, **kwargs) -> None:
        async with asyncio.timeout(1):
            await self.manager(**kwargs).initialize(flow)

    async def set_flow(self, flow: Flow | str, **kwargs) -> None:
        async with asyncio.timeout(1):
            await self.flow_manager.set_flow(flow, **kwargs)

    async def enter(self, node: NodeConfig) -> None:
        async with asyncio.timeout(1):
            await self.flow_manager.set_node_from_config(node)

    async def take(self, name: str, *, node: FlowNode) -> bool:
        async with asyncio.timeout(1):
            return await self.flow_manager.take_exit(name, node=node)

    async def test_a_flow_is_got_by_its_id(self):
        first, second = make_flows(self.handlers)

        async def load(flow_id: str) -> Flow | None:
            await asyncio.sleep(0)
            return {"second": second}.get(flow_id)

        for flows, node in (({"second": second}, None), (load, "other")):
            with self.subTest(flows=flows):
                await self.start(first, flows=flows)
                await self.set_flow("second", initial_node=node, state={"caller": "Ann"})

                self.assertIs(self.flow_manager.flow, second)
                self.assertEqual(self.flow_manager.current_node, node or "hello")
                self.assertEqual(self.flow_manager.state, {"caller": "Ann"})

    async def test_a_move_that_cant_be_made_raises_and_changes_nothing(self):
        broken = {
            "missing": prompt("{{ missing }}"),
            "unhandled": prompt("unhandled", pre_actions=[{"type": "notify"}]),
        }
        first, second = make_flows(self.handlers, second=broken)

        def flows(flow_id: str):
            if flow_id == "failing":
                raise LookupError(flow_id)
            return {"second": second, "odd": "not a flow"}.get(flow_id)

        with self.assertRaises(FlowTransitionError):
            await self.manager(flows=flows).set_flow(second, state={"caller": "Ann"})
        await self.start(first)
        with self.assertRaisesRegex(FlowError, "given no flows"):
            await self.set_flow("second", state={"caller": "Ann"})

        await self.start(first, flows=flows)
        self.log.clear()
        refused = [
            ("nowhere", {}, FlowError),
            ("failing", {}, FlowError),
            ("odd", {}, FlowError),
            ("second", {"initial_node": "nowhere", "state": {"caller": "Ann"}}, FlowError),
            ("second", {"state": {"other": 1}}, FlowTransitionError),
            ("second", {"initial_node": "missing", "state": {"caller": "Ann"}}, FlowError),
            ("second", {"initial_node": "unhandled", "state": {"caller": "Ann"}}, FlowError),
        ]
        for flow, kwargs, error in refused:
            with self.subTest(flow=flow, **kwargs):
                with self.assertRaises(error):
                    await self.set_flow(flow, **kwargs)

        self.assertIs(self.flow_manager.flow, first)
        self.assertEqual(self.flow_manager.current_node, "start")
        self.assertEqual(self.flow_manager.state, {})
        self.assertEqual(self.log, [])

    async def test_a_move_asked_for_entering_a_node_is_made_after_it(self):
        left_in = []

        async def go(flow_manager):
            await flow_manager.set_flow("second", state={"caller": "Ann"})

        async def leave(flow_manager):
            left_in.append(flow_manager.flow.config.id)

        self.handlers.update(go=go, leave=leave)
        go_on = {"ready": {"transition_to": "go", "later": True}}
        first, second = make_flows(
            self.handlers,
            first={
                "start": prompt("start", on_enter=["remember"], exits=go_on),
                "go": prompt("go", on_enter=["go"], on_leave=["leave"]),
            },
        )
        await self.start(first, flows={"second": second})
        await self.enter(first.node("middle"))
        (start,) = self.handed

        self.assertTrue(await self.take("ready", node=start))

        self.assertIs(self.flow_manager.flow, second)
        self.assertEqual(left_in, ["first"])
        self.assertEqual(
            self.log,
            ["entered start", "run", "entered middle", "run", "entered go", "entered hello", "run"],
        )
        self.assertEqual(list(get_advertised_tool_handlers(self.worker)), ["where_else"])
        self.assertFalse(await self.take("ready", node=start))
        self.assertEqual(self.flow_manager.current_node, "hello")

    async def test_a_move_another_change_takes_the_place_of_is_logged(self):
        async def go(flow_manager):
            await flow_manager.set_flow("second", state={"caller": "Ann"})
            await flow_manager.set_node_from_config(make_node("instead"))

        self.handlers["go"] = go
        first, second = make_flows(self.handlers, first={"go": prompt("go", on_enter=["go"])})
        await self.start(first, flows={"second": second})
        await self.enter(first.node("go"))

        self.assertIs(self.flow_manager.flow, first)
        self.assertEqual(self.flow_manager.current_node, "instead")
        self.assertEqual(self.flow_manager.state, {"caller": "Ann"})
        self.assertIn(
            "The move to flow 'second' is not made: another node change took its place",
            self.warnings,
        )

    async def test_a_move_whose_node_fails_to_enter_leaves_the_manager_in_its_flow(self):
        async def fail(action, flow_manager):
            raise RuntimeError("the line is down")

        self.handlers["fail"] = fail
        down = {"down": prompt("down", pre_actions=[{"type": "dial", "handler": "fail"}])}
        first, second = make_flows(self.handlers, second=down)
        await self.start(first)
        (start,) = self.handed

        with self.assertRaises(FlowError):
            await self.set_flow(second, initial_node="down", state={"caller": "Ann"})
        await self.enter(first.node("middle"))

        self.assertIs(self.flow_manager.flow, first)
        self.assertTrue(await self.take("ready", node=start))


class TestSetFlowOnAPipeline(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pipeline = FlowPipeline()
        self.llm = self.pipeline.llm
        self.flow_manager = self.pipeline.flow_manager
        self.warnings: list[str] = []
        sink = logger.add(lambda m: self.warnings.append(m.record["message"]), level="WARNING")
        self.addCleanup(logger.remove, sink)
        await self.pipeline.start()

    async def asyncTearDown(self):
        await self.pipeline.stop()

    async def test_a_function_of_the_flow_left_moves_nowhere(self):
        called, release = asyncio.Event(), asyncio.Event()

        # Not asynchronous, so its result takes the place of its IN_PROGRESS message.
        @flows_tool_options(cancel_on_interruption=True)
        async def slow(flow_manager):
            """Look something up."""
            called.set()
            await release.wait()
            return {"status": "done"}

        async def go(flow_manager):
            await flow_manager.set_flow(second, state={"caller": "Ann"})

        start = prompt("start", functions=[{"name": "slow", "transition_to": "middle"}])
        first, second = make_flows({"slow": slow}, first={"start": start})
        await asyncio.wait_for(self.flow_manager.initialize(first), timeout=2.0)
        await self.pipeline.user_says("look it up", ["slow"])
        await asyncio.wait_for(called.wait(), timeout=2.0)

        # The code entering a node moves the call on while the function runs.
        await asyncio.wait_for(
            self.flow_manager.set_node_from_config(make_node("aside", on_enter=[go])), timeout=2.0
        )
        self.assertIs(self.flow_manager.flow, second)
        release.set()
        await self.pipeline.until(lambda: self.pipeline.result_of("slow") is not None)
        await self.pipeline.settle()

        self.assertEqual(self.flow_manager.current_node, "hello")
        self.assertEqual(self.pipeline.entered, ["start", "aside", "hello"])
        self.assertEqual(self.pipeline.result_of("slow"), {"status": "done"})
        self.assertIn(
            "Not moving to node middle: function slow is of a flow the manager has left",
            self.warnings,
        )
        # The node entered ran the LLM; the result left behind doesn't.
        self.assertEqual(self.llm.runs, [["where", "slow"], ["where", "slow"], ["where_else"]])

    async def test_a_function_of_a_failed_start_moves_the_manager_started_again(self):
        called, release = asyncio.Event(), asyncio.Event()

        async def slow(args, flow_manager):
            called.set()
            await release.wait()
            return {"status": "done"}, make_node("next")

        async def fail(action, flow_manager):
            raise RuntimeError("no")

        start = make_node(
            "start",
            functions=[make_function("slow", slow)],
            post_actions=[{"type": "fail", "handler": fail}],
        )
        self.llm.script.append(["slow"])
        with self.assertRaises(FlowInitializationError):
            await asyncio.wait_for(self.flow_manager.initialize(start), timeout=2.0)
        await asyncio.wait_for(called.wait(), timeout=2.0)
        await asyncio.wait_for(self.flow_manager.initialize(make_node("again")), timeout=2.0)
        release.set()
        await self.pipeline.until(lambda: self.flow_manager.current_node == "next")
        await self.pipeline.settle()

        self.assertEqual(self.pipeline.entered, ["start", "again", "next"])
        self.assertFalse([w for w in self.warnings if "the manager has left" in w])


if __name__ == "__main__":
    unittest.main()
