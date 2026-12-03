#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Starting a FlowManager on a Flow."""

import asyncio
import unittest
from unittest.mock import MagicMock, PropertyMock

from pydantic import ValidationError

from pipecat.flows import (
    Flow,
    FlowConfig,
    FlowInitializationError,
    FlowManager,
)
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import (
    FlowPipeline,
    get_advertised_tool_handlers,
    make_mock_worker,
    make_node,
)


async def where(flow_manager):
    """Say who answers."""
    return {"from": "flow"}


async def done(flow_manager):
    """Finish."""


async def where_in_python(flow_manager):
    """Say who answers."""
    return {"from": "manager"}, None


async def help_in_python(flow_manager):
    """Offer help."""
    return {"help": True}, None


# The manager's own global function, offered under the flow's global function's name.
where_in_python.__name__ = "where"


def make_flow(**fields) -> Flow:
    config = {
        "initial_node": "greet",
        "nodes": {
            "greet": {
                "task_messages": [{"role": "developer", "content": "Greet {{ caller }}."}],
                "functions": [{"name": "done"}],
            },
            "b": {"task_messages": [{"role": "developer", "content": "b"}]},
        },
        "global_functions": [{"name": "where"}],
        **fields,
    }
    return Flow(FlowConfig.model_validate(config), handlers={"where": where, "done": done})


class TestStart(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker = make_mock_worker()
        self.aggregators = MagicMock()
        type(self.aggregators.assistant.return_value).has_function_calls_in_progress = PropertyMock(
            return_value=False
        )
        self.llm = OpenAILLMService(api_key="test-key")
        self.flow_manager = FlowManager(
            worker=self.worker,
            llm=self.llm,
            context_aggregator=self.aggregators,
            global_functions=[where_in_python, help_in_python],
        )

    async def initialize(self, node, **kwargs) -> None:
        async with asyncio.timeout(1):
            await self.flow_manager.initialize(node, **kwargs)

    def queued_prompts(self) -> list[str]:
        return [
            message["content"]
            for call in self.worker.queue_frames.call_args_list
            for frame in call.args[0]
            for message in getattr(frame, "messages", [])
        ]

    async def call(self, handler) -> object:
        results = []

        async def result_callback(result, *, properties=None):
            results.append(result)

        params = FunctionCallParams(
            function_name="f",
            tool_call_id="t1",
            arguments={},
            llm=self.llm,
            pipeline_worker=self.worker,
            context=None,
            result_callback=result_callback,
        )
        await asyncio.wait_for(handler(params), timeout=1)
        return results[0]

    async def test_initialize_runs_a_flow_with_the_state_given(self):
        flow = make_flow(id="repairs", inputs=["caller", "shop"])
        self.flow_manager.state["shop"] = "Corner Cycles"

        await self.initialize(flow, state={"caller": "Ann"})

        self.assertIs(self.flow_manager.flow, flow)
        self.assertEqual(self.flow_manager.current_node, "greet")
        self.assertEqual(self.flow_manager.state, {"shop": "Corner Cycles", "caller": "Ann"})
        self.assertIn("Greet Ann.", self.queued_prompts())

    async def test_missing_inputs_change_nothing(self):
        with self.assertRaises(FlowInitializationError) as cm:
            await self.initialize(make_flow(id="repairs", inputs=["caller"]), state={"other": 1})

        self.assertIn("flow 'repairs'", str(cm.exception))
        self.assertIn("'caller'", str(cm.exception))
        self.assertFalse(self.flow_manager.initialized)
        self.assertIsNone(self.flow_manager.flow)
        self.assertEqual(self.flow_manager.state, {})
        self.worker.queue_frames.assert_not_called()

    async def test_a_manager_starts_on_a_flow_once(self):
        flow = make_flow()
        await self.initialize(flow, state={"caller": "Ann"})

        with self.assertRaises(FlowInitializationError):
            await self.initialize(make_flow(), state={"caller": "Bo"})
        await self.initialize(make_node("other"), state={"caller": "Bo"})

        self.assertIs(self.flow_manager.flow, flow)
        self.assertEqual(self.flow_manager.current_node, "greet")
        self.assertEqual(self.flow_manager.state, {"caller": "Ann"})

    async def test_a_failing_first_node_leaves_the_manager_running_no_flow(self):
        flow = make_flow()
        with self.assertRaises(FlowInitializationError):
            await self.initialize(flow)
        self.assertFalse(self.flow_manager.initialized)
        self.assertIsNone(self.flow_manager.flow)

        await self.initialize(flow, state={"caller": "Ann"})
        self.assertIs(self.flow_manager.flow, flow)

    async def test_state_is_added_for_a_node_config_too(self):
        prompt = [{"role": "developer", "content": "Hi {{ caller }}."}]
        await self.initialize(make_node("a", task_messages=prompt), state={"caller": "Ann"})
        self.assertIn("Hi Ann.", self.queued_prompts())
        self.assertIsNone(self.flow_manager.flow)

    async def test_setting_a_node_keeps_the_flow(self):
        flow = make_flow()
        await self.initialize(flow, state={"caller": "Ann"})
        async with asyncio.timeout(1):
            await self.flow_manager.set_node_from_config(make_node("elsewhere"))
        self.assertIs(self.flow_manager.flow, flow)

    async def test_the_flows_global_functions_replace_the_managers_of_the_same_name(self):
        await self.initialize(make_flow(), state={"caller": "Ann"})

        handlers = get_advertised_tool_handlers(self.worker)
        self.assertEqual(list(handlers), ["where", "help_in_python", "done"])
        self.assertEqual(await self.call(handlers["where"]), {"from": "flow"})

    async def test_a_flows_global_functions_given_twice_are_offered_once(self):
        flow = make_flow()
        flow_manager = FlowManager(
            worker=self.worker,
            llm=self.llm,
            context_aggregator=self.aggregators,
            global_functions=flow.global_functions,
        )
        async with asyncio.timeout(1):
            await flow_manager.initialize(flow, state={"caller": "Ann"})

        self.assertEqual(list(get_advertised_tool_handlers(self.worker)), ["where", "done"])


class TestConfig(unittest.TestCase):
    def test_id_and_inputs(self):
        flow = make_flow(id="repairs", inputs=["caller"])
        self.assertEqual((flow.config.id, flow.config.inputs), ("repairs", ["caller"]))
        self.assertEqual((make_flow().config.id, make_flow().config.inputs), (None, []))
        with self.assertRaises(ValidationError):
            make_flow(id="")


class TestCall(unittest.IsolatedAsyncioTestCase):
    async def test_a_call_starts_on_a_flow(self):
        flow = make_flow(id="repairs", inputs=["caller"])
        pipeline = FlowPipeline(global_functions=[where_in_python])
        await pipeline.start()
        try:
            await asyncio.wait_for(
                pipeline.flow_manager.initialize(flow, state={"caller": "Ann"}), 2
            )
            await pipeline.until(lambda: len(pipeline.llm.runs) == 1)

            await pipeline.user_says("who's there?", ["where"])
            await pipeline.until(lambda: pipeline.result_of("where") is not None)
        finally:
            await pipeline.stop()

        self.assertEqual(pipeline.llm.runs[0], ["where", "done"])
        self.assertEqual(pipeline.result_of("where"), {"from": "flow"})
        self.assertIn("Greet Ann.", [m.get("content") for m in pipeline.context.get_messages()])


if __name__ == "__main__":
    unittest.main()
