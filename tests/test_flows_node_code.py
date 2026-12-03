#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The node, and its data, handed to the code that asks for it."""

import asyncio
import functools
import unittest
from unittest.mock import MagicMock, PropertyMock

from pydantic import ValidationError

from pipecat.flows import (
    Flow,
    FlowConfig,
    FlowError,
    FlowManager,
    FlowNode,
    FlowReferenceError,
    InvalidFunctionError,
    NodeData,
)
from pipecat.flows.types import FlowsDirectFunctionWrapper
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import (
    FlowPipeline,
    get_advertised_tool_handlers,
    make_mock_worker,
    make_node,
)


class Lookup(NodeData):
    table: str
    limit: int = 10


class Table(NodeData):
    """Reads the table from the node's metadata rather than its data."""

    table: str

    @classmethod
    def from_node(cls, node: FlowNode) -> "Table":
        return cls(table=(node.metadata or {})["table"])


async def look_up(flow_manager, node: FlowNode, lookup: Lookup, query: str | None = None):
    """Look something up.

    Args:
        query: What to look for.
    """
    return {"node": node.name, "table": lookup.table, "limit": lookup.limit, "query": query}


async def where(flow_manager, node: FlowNode):
    """Say which node the call is at."""
    return {"node": node.name}


async def where_in_python(flow_manager, node: FlowNode):
    """Say which node the call is at, in a flow built in Python."""
    return {"node": node.name}, None


def flow_config(**nodes: dict) -> FlowConfig:
    return FlowConfig.model_validate(
        {
            "initial_node": next(iter(nodes)),
            "nodes": {
                name: {"task_messages": [{"role": "developer", "content": name}], **fields}
                for name, fields in nodes.items()
            },
            "global_functions": [{"name": "where"}],
        }
    )


HANDLERS = {"look_up": look_up, "where": where}


class TestWrapper(unittest.IsolatedAsyncioTestCase):
    async def test_node_parameters_are_hidden_and_filled_in(self):
        wrapper = FlowsDirectFunctionWrapper(look_up)
        self.assertEqual(list(wrapper.properties), ["query"])
        self.assertEqual(wrapper.required, [])

        node = FlowNode("a", data={"table": "orders"})
        result = await wrapper.invoke(
            {"query": "q", "node": "invented", "lookup": {}}, MagicMock(), node=node
        )
        self.assertEqual(result, {"node": "a", "table": "orders", "limit": 10, "query": "q"})

    async def test_a_function_that_takes_its_node_needs_one(self):
        with self.assertRaises(FlowError):
            await FlowsDirectFunctionWrapper(where).invoke({}, MagicMock())

    async def test_from_node_reads_the_node(self):
        async def table(flow_manager, table: Table):
            """Name the table."""
            return table.table

        node = FlowNode("a", metadata={"table": "stock"})
        self.assertEqual(
            await FlowsDirectFunctionWrapper(table).invoke({}, None, node=node), "stock"
        )
        self.assertEqual(Lookup.from_node(FlowNode("a", data={"table": "t"})).limit, 10)
        with self.assertRaises(ValidationError):
            Lookup.from_node(FlowNode("a"))

    def test_an_annotation_built_from_a_node_type_is_refused(self):
        async def optional(flow_manager, node: FlowNode | None):
            """Optional node."""

        async def many(flow_manager, lookups: list[Lookup]):
            """Many lookups."""

        for function in (optional, many):
            with self.assertRaises(InvalidFunctionError):
                FlowsDirectFunctionWrapper(function)

    async def test_a_partial_carrying_annotations_has_them_read(self):
        async def bound(flow_manager, prefix, node, query):
            """Bound."""
            return f"{prefix}{node.name}:{query}"

        partial = functools.partial(bound, prefix=">")
        partial.__name__ = "bound"
        partial.__doc__ = bound.__doc__
        partial.__annotations__ = {"node": FlowNode, "query": str}
        wrapper = FlowsDirectFunctionWrapper(partial)
        self.assertEqual(wrapper.required, ["query"])
        result = await wrapper.invoke({"query": "q"}, None, node=FlowNode("a"))
        self.assertEqual(result, ">a:q")

    def test_flow_node_is_compared_by_identity(self):
        self.assertNotEqual(FlowNode("a"), FlowNode("a"))
        self.assertNotIn("_visit", repr(FlowNode("a")))


class TestFlow(unittest.TestCase):
    def test_node_data_reaches_the_node_config(self):
        flow = Flow(flow_config(a={"data": {"table": "orders"}}), handlers=HANDLERS)
        self.assertEqual(flow.node("a")["data"], {"table": "orders"})

    def test_data_that_does_not_fit_is_reported(self):
        cfg = flow_config(
            a={"functions": [{"name": "look_up"}], "data": {"table": "orders", "limit": "x"}},
            b={"functions": [{"name": "look_up"}]},
            c={},
        )
        with self.assertRaises(FlowReferenceError) as cm:
            Flow(cfg, handlers=HANDLERS)
        problems = [(p.code, p.node, p.function) for p in cm.exception.problems]
        self.assertEqual(
            problems,
            [("invalid_node_data", "a", "look_up"), ("invalid_node_data", "b", "look_up")],
        )
        self.assertIn("limit:", cm.exception.problems[0].message)

    def test_a_global_function_is_checked_at_every_node(self):
        cfg = flow_config(a={"data": {"table": "orders"}}, b={})
        cfg.global_functions[0].name = "look_up"
        with self.assertRaises(FlowReferenceError) as cm:
            Flow(cfg, handlers=HANDLERS)
        self.assertEqual([p.node for p in cm.exception.problems], ["b"])

    def test_a_node_that_runs_a_flow_takes_no_data(self):
        data = {
            "initial_node": "a",
            "nodes": {"a": {"flow": "sub", "data": {}}},
            "flows": {
                "sub": {
                    "initial_node": "x",
                    "nodes": {"x": {"task_messages": [{"role": "developer", "content": "x"}]}},
                }
            },
        }
        with self.assertRaises(ValidationError):
            FlowConfig.model_validate(data)


class TestManager(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker = make_mock_worker()
        assistant = MagicMock()
        type(assistant).has_function_calls_in_progress = PropertyMock(return_value=False)
        aggregator = MagicMock()
        aggregator.assistant = MagicMock(return_value=assistant)
        self.llm = OpenAILLMService(api_key="test-key")
        self.flow_manager = FlowManager(
            worker=self.worker,
            llm=self.llm,
            context_aggregator=aggregator,
            global_functions=[where_in_python],
        )

    async def call(self, handler, arguments: dict) -> object:
        results = []

        async def result_callback(result, *, properties=None):
            results.append(result)

        params = FunctionCallParams(
            function_name="f",
            tool_call_id="t1",
            arguments=arguments,
            llm=self.llm,
            pipeline_worker=self.worker,
            context=None,
            result_callback=result_callback,
        )
        await asyncio.wait_for(handler(params), timeout=2.0)
        return results[0]

    async def test_functions_get_the_node_they_were_offered_at(self):
        async def look_up_here(flow_manager, node: FlowNode, lookup: Lookup):
            """Look up."""
            return {"node": node.name, "parent": node.parent, "table": lookup.table}, None

        a = make_node(
            "a", functions=[look_up_here], data={"table": "orders"}, metadata={"m": 1}, parent="p"
        )
        await asyncio.wait_for(self.flow_manager.initialize(a), timeout=2.0)
        handlers = get_advertised_tool_handlers(self.worker)

        await asyncio.wait_for(self.flow_manager.set_node_from_config(make_node("b")), timeout=2.0)
        self.assertEqual(
            await self.call(handlers["look_up_here"], {}),
            {"node": "a", "parent": "p", "table": "orders"},
        )
        self.assertEqual(await self.call(handlers["where_in_python"], {}), {"node": "a"})
        at_b = get_advertised_tool_handlers(self.worker)["where_in_python"]
        self.assertEqual(await self.call(at_b, {}), {"node": "b"})


class TestCall(unittest.IsolatedAsyncioTestCase):
    async def test_a_configured_flow_hands_each_call_its_node(self):
        cfg = flow_config(
            a={"functions": [{"name": "look_up", "transition_to": "b"}], "data": {"table": "o"}},
            b={"functions": [{"name": "look_up"}], "data": {"table": "s", "limit": 2}},
        )
        flow = Flow(cfg, handlers=HANDLERS)
        pipeline = FlowPipeline(global_functions=flow.global_functions)
        await pipeline.start()
        try:
            await asyncio.wait_for(pipeline.flow_manager.initialize(flow.initial_node), 2.0)
            await pipeline.until(lambda: len(pipeline.llm.runs) == 1)

            await pipeline.user_says("go", ["look_up"])
            await pipeline.until(lambda: pipeline.entered == ["a", "b"])
            await pipeline.until(lambda: len(pipeline.llm.runs) == 3)
            first = pipeline.result_of("look_up")

            await pipeline.user_says("again", ["where", "look_up"])
            await pipeline.until(lambda: pipeline.result_of("where") is not None)
            await pipeline.until(lambda: pipeline.result_of("look_up") != first)
        finally:
            await pipeline.stop()

        self.assertEqual(first, {"node": "a", "table": "o", "limit": 10, "query": None})
        self.assertEqual(pipeline.result_of("where"), {"node": "b"})
        self.assertEqual(
            pipeline.result_of("look_up"), {"node": "b", "table": "s", "limit": 2, "query": None}
        )


if __name__ == "__main__":
    unittest.main()
