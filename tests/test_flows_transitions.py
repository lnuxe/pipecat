#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""When FlowManager makes the transition an edge function returned, on a running pipeline."""

import asyncio
import unittest

from pipecat.frames.frames import InterruptionFrame
from tests.flows_test_helpers import FlowPipeline, make_function, make_node

START = ["finish", "lookup"]
NEXT = ["note"]


class TestTransitions(unittest.IsolatedAsyncioTestCase):
    """``finish`` moves from ``start`` to ``next`` while ``lookup`` may still be running."""

    async def asyncSetUp(self):
        self.pipeline = FlowPipeline()
        self.llm = self.pipeline.llm
        self.flow_manager = self.pipeline.flow_manager
        self.release_lookup = asyncio.Event()
        await self.pipeline.start()

    async def asyncTearDown(self):
        await self.pipeline.stop()

    async def start(self, *, next_fields: dict | None = None, **lookup_options):
        """Enter ``start``; its ``lookup`` returns once ``release_lookup`` is set."""

        async def finish(args, flow_manager):
            node = make_node("next", functions=[make_function("note", note)], **next_fields or {})
            return None, node

        async def lookup(args, flow_manager):
            await self.release_lookup.wait()
            return {"status": "found"}, None

        async def note(args, flow_manager):
            return {"status": "noted"}, None

        node = make_node(
            "start",
            functions=[
                make_function("finish", finish),
                make_function("lookup", lookup, **lookup_options),
            ],
        )
        await asyncio.wait_for(self.flow_manager.initialize(node), timeout=2.0)
        await self.pipeline.until(lambda: self.llm.runs == [START])

    async def finish_while_lookup_runs(self):
        await self.pipeline.user_says("go", ["finish", "lookup"])
        await self.pipeline.until(lambda: self.pipeline.result_of("finish") is not None)
        await self.pipeline.settle()
        self.assertEqual(self.flow_manager.current_node, "start")

    async def test_waits_for_a_call_still_running(self):
        await self.start()
        await self.finish_while_lookup_runs()

        self.release_lookup.set()
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])
        await self.pipeline.settle()

        self.assertEqual(self.pipeline.result_of("lookup"), {"status": "found"})
        self.assertEqual(self.pipeline.entered, ["start", "next"])
        self.assertEqual(self.llm.runs, [START, START, NEXT])

    async def test_made_when_the_other_call_is_interrupted(self):
        await self.start(cancel_on_interruption=True)
        await self.finish_while_lookup_runs()

        await self.pipeline.worker.queue_frame(InterruptionFrame())
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])
        await self.pipeline.settle()
        self.assertEqual(self.llm.runs, [START, START, NEXT])

        # Nothing is left waiting for a later call to make.
        await self.pipeline.user_says("note it", ["note"])
        await self.pipeline.until(lambda: len(self.llm.runs) == 5)
        await self.pipeline.settle()
        self.assertEqual(self.llm.runs[3:], [NEXT, NEXT])
        self.assertEqual(self.pipeline.entered, ["start", "next"])

    async def test_made_when_the_other_call_is_cancelled(self):
        await self.start()
        await self.finish_while_lookup_runs()

        await asyncio.wait_for(self.llm.cancel_function_calls(), timeout=2.0)
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])
        await self.pipeline.settle()

        self.assertEqual(self.pipeline.entered, ["start", "next"])
        self.assertEqual(self.llm.runs, [START, START, NEXT])

    async def test_made_when_the_other_call_times_out(self):
        await self.start(timeout_secs=0.2)
        await self.finish_while_lookup_runs()

        # The timeout asks for a run of its own, so only the last run is known.
        await self.pipeline.until(lambda: self.pipeline.entered == ["start", "next"])
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])

    async def test_made_when_an_async_call_from_an_earlier_turn_ends(self):
        await self.start(cancel_on_interruption=False)
        await self.pipeline.user_says("look it up", ["lookup"])
        await self.pipeline.settle()
        await self.pipeline.user_says("go", ["finish"])
        await self.pipeline.until(lambda: self.pipeline.result_of("finish") is not None)
        await self.pipeline.settle()
        self.assertEqual(self.flow_manager.current_node, "start")
        runs = len(self.llm.runs)

        self.release_lookup.set()
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [NEXT])
        await self.pipeline.settle()

        self.assertEqual(self.pipeline.entered, ["start", "next"])
        self.assertEqual(self.llm.runs[runs:], [NEXT])

    async def test_dropped_when_the_flow_leaves_its_node_first(self):
        entering, release = asyncio.Event(), asyncio.Event()

        async def hold(action, flow_manager):
            entering.set()
            await release.wait()

        await self.start()
        elsewhere = asyncio.create_task(
            self.flow_manager.set_node_from_config(
                make_node("elsewhere", pre_actions=[{"type": "hold", "handler": hold}])
            )
        )
        await asyncio.wait_for(entering.wait(), timeout=2.0)
        await self.pipeline.user_says("go", ["finish"])
        await self.pipeline.until(lambda: self.pipeline.result_of("finish") is not None)
        await self.pipeline.settle()

        release.set()
        await asyncio.wait_for(elsewhere, timeout=2.0)
        await self.pipeline.until(lambda: self.llm.runs[-1:] == [[]])
        await self.pipeline.settle()

        self.assertEqual(self.pipeline.entered, ["start", "elsewhere"])
        self.assertEqual(self.llm.runs, [START, START, []])

    async def test_entry_in_progress_ends_with_the_pipeline(self):
        entering = asyncio.Event()
        cancelled = asyncio.Event()

        async def wait(action, flow_manager):
            entering.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        await self.start(
            next_fields={"pre_actions": [{"type": "wait", "handler": wait}]},
            cancel_on_interruption=True,
        )
        await self.finish_while_lookup_runs()
        await self.pipeline.worker.queue_frame(InterruptionFrame())
        await asyncio.wait_for(entering.wait(), timeout=2.0)

        await self.pipeline.stop()

        self.assertTrue(cancelled.is_set())


if __name__ == "__main__":
    unittest.main()
