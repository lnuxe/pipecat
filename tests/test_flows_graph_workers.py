#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Worker node types: handing work to the agent's workers, and hearing what comes back."""

import asyncio
import gc
import json
import weakref
from collections import defaultdict
from typing import Any

import pytest

from pipecat.bus import BusJobRequestMessage
from pipecat.flows import Flow, FlowConfig, FlowNode
from pipecat.flows.graph import (
    JobAggregator,
    JobWait,
    Node,
    NodeDeclarationError,
    NodeRegistry,
    WorkerNode,
    export_flow_config,
    on_enter,
    outcome,
    setting,
    transition,
    validate_graph,
)
from pipecat.flows.graph.workers import _Job, _Saved
from pipecat.pipeline.job_context import JobStatus
from pipecat.pipeline.job_decorator import job
from pipecat.workers.base_worker import BaseWorker
from tests.flows_graph_helpers import graph
from tests.flows_test_helpers import FlowPipeline, make_node


class Library(BaseWorker):
    """Looks things up: at once, or once a test opens the job's gate."""

    def __init__(self):
        super().__init__("library")
        self.asked: list[dict] = []
        self.job_ids: dict[str, str] = {}
        self.inputs: list[dict | None] = []
        self.cancels: list[str | None] = []
        self.gates: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)

    def release(self, *keys: str) -> None:
        for key in keys:
            self.gates[key].set()

    @job(name="look_up")
    async def look_up(self, message: BusJobRequestMessage):
        settings = (message.payload or {})["settings"]
        key, how = settings["key"], settings["how"]
        self.asked.append(message.payload or {})
        self.job_ids[key] = message.job_id
        if how == "later":
            await self.gates[key].wait()
        status = {"badly": JobStatus.ERROR, "gives_up": JobStatus.CANCELLED}.get(how)
        await self.send_job_response(
            message.job_id, {"found": key}, status=status or JobStatus.COMPLETED
        )

    async def on_job_input(self, message):
        self.inputs.append(message.data)

    async def on_job_cancelled(self, message):
        self.cancels.append(message.reason)


class LookUp(WorkerNode):
    """Looks something up in the library."""

    type = "look_up"
    worker = "library"
    job = "look_up"
    steerable = True
    reads = ["question"]

    class Settings(WorkerNode.Settings):
        timeout_secs: float = setting(5, min=0.01)
        key: str = setting("a")
        how: str = setting("later")


class Ghost(LookUp):
    """Asks a worker nobody runs."""

    type = "ghost"
    worker = "ghost"


class Keep(LookUp):
    """Looks something up, and keeps all that its answer's exit says."""

    type = "keep"
    complete = outcome(
        "complete", label="answered", later=True, save=["jobs", "job_notes"], save_as="came"
    )


class QuickWait(JobWait):
    """Waits for as little time as a test likes."""

    class Settings(JobWait.Settings):
        timeout_secs: float = setting(5, min=0.01)


class Slow(Node):
    """Takes as long to enter as a test likes, as a node with slow pre-actions would."""

    type = "slow"
    task_messages = ["Carry on."]
    go = transition("go", "Go on.")

    @on_enter
    async def take_a_while(flow_manager: Any):
        await flow_manager.state["gate"].wait()


async def hold_on(flow_manager: Any):
    """Keep the caller a moment."""
    flow_manager.state["held"] = True
    await flow_manager.state["hold"].wait()
    return {"held": True}


async def change_it(flow_manager: Any, change: str = "brakes, not gears"):
    """Change what is being looked up.

    Args:
        change: What to change.
    """
    return {"changed": await LookUp.steer(flow_manager, change)}


async def never_mind(flow_manager: Any):
    """Stop looking it up."""
    return {"stopped": await LookUp.cancel(flow_manager, "the caller changed their mind")}


REGISTRY = NodeRegistry(
    node_types=[LookUp, Ghost, Keep, QuickWait, Slow],
    global_functions=[hold_on, change_it, never_mind],
    inputs={"question": "What the caller asked."},
)

TYPES = {"start": "start", "ask": "look_up", "ghost": "ghost", "keep": "keep", "wait": "job_wait"}
TYPES |= {"gather": "job_aggregator", "slow": "slow"}
WAY_ON = {"start": "next", "look_up": "started", "ghost": "started", "keep": "started"}
WAY_ON |= {"task": "go", "slow": "go"}
WAY_ON |= {"job_wait": "complete", "job_aggregator": "collected"}
GO = {"name": "go", "description": "Go on."}
NOW = {"how": "now"}


def node(id: str) -> tuple[str, dict[str, Any]]:
    """A node by its id: ``ask``, ``keep`` and ``ghost`` ones look ``<id>`` up, ``talk`` goes on."""
    kind = id.rstrip("_0123456789")
    if kind in TYPES:
        return TYPES[kind], {"key": id} if kind in ("ask", "keep", "ghost") else {}
    task = "Answer with {{ job_notes }}" if id == "answer" else f"{id}."
    return "task", {"task": task, "transitions": [GO] if kind == "talk" else []}


def document(*path: str, wires: tuple | list = (), **settings: dict) -> dict:
    """Start, then ``path``, each node wired on to the next, then ``answer``; ``wires`` win."""
    steps = ["start", *path, "answer"]
    links = [(a, WAY_ON[node(a)[0]], b) for a, b in zip(steps, steps[1:])]
    for wait in [id for id in path if id.startswith("wait")]:
        links += [(wait, way_out, "sorry") for way_out in ("timed_out", "failed", "stopped")]
    links = [link for link in links if link[:2] not in {w[:2] for w in wires}] + list(wires)
    nodes = {id: node(id) for link in links for id in (link[0], link[2])}
    for id, given in settings.items():
        nodes[id] = (nodes[id][0], {**nodes[id][1], **given})
    return {"format": "1", "flow": graph(nodes, *links)}


class Call:
    """A call on a pipeline, with the library on its bus and every exit asked for noted."""

    def __init__(self):
        self.library = Library()
        self.pipeline = FlowPipeline(workers=[self.library])
        self.fm = self.pipeline.flow_manager
        self.llm = self.pipeline.llm
        self.asked: list[tuple[str, str]] = []
        self.taken: list[tuple[str, str, bool]] = []
        # Jobs whose `async with` was left: routed, up to its first await, before `until` sees it.
        self.over: list[str] = []
        take_exit, ask = self.fm.take_exit, self.pipeline.worker.job

        async def taking(name, result=None, *, node=None):
            self.asked.append((node.name if node else "", name))
            taken = await take_exit(name, result, node=node)
            self.taken.append((node.name if node else "", name, taken))
            return taken

        def asking(worker_name, *, params):
            return Watched(ask(worker_name, params=params), self.over, params.payload)

        self.fm.take_exit = taking
        self.pipeline.worker.job = asking

    async def __aenter__(self) -> "Call":
        started = asyncio.Event()
        self.pipeline.worker.event_handler("on_pipeline_started")(lambda *_: started.set())
        await self.pipeline.start()
        await asyncio.wait_for(started.wait(), timeout=2.0)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.pipeline.stop()

    async def start(self, document: dict, *, ejected: bool = False, **state: Any) -> None:
        config = export_flow_config(document, REGISTRY)
        if ejected:
            config = FlowConfig.from_json(
                json.dumps(config.model_dump(mode="json", exclude_unset=True))
            )
        async with asyncio.timeout(2):
            await self.fm.initialize(
                Flow(config, handlers=REGISTRY), state={"question": "q", **state}
            )

    async def until(self, reached) -> None:
        await self.pipeline.until(reached)

    def told(self) -> list[str]:
        return [
            m["content"]
            for m in self.pipeline.context.get_messages()
            if "came back" in str(m.get("content"))
        ]

    def contents(self) -> list[str]:
        return [str(m.get("content")) for m in self.pipeline.context.get_messages()]


class Watched:
    """A job's context that notes when its block is left."""

    def __init__(self, context, over: list[str], payload: dict):
        self.context, self.over, self.key = context, over, payload["settings"]["key"]

    async def __aenter__(self):
        return await self.context.__aenter__()

    async def __aexit__(self, *exc):
        try:
            return await self.context.__aexit__(*exc)
        finally:
            self.over.append(self.key)


def found(*keys: str) -> str:
    return "\n".join(f'{key}: {{"found": "{key}"}}' for key in keys)


def completed(*keys: str) -> dict[str, dict]:
    return {key: {"status": "completed", "response": {"found": key}, "error": None} for key in keys}


def test_a_worker_node_type_brings_the_job_node_types_and_names_its_worker():
    with pytest.raises(NodeDeclarationError, match="names its worker"):

        class Nobody(WorkerNode):
            """Hands work to nobody."""

            type = "nobody"

    with pytest.raises(NodeDeclarationError, match="WorkerNode defines 'cancel'"):

        class Canceller(WorkerNode):
            """Names an outcome as the code that stops its jobs."""

            type = "canceller"
            worker = "library"
            cancel = outcome("cancel")

    with pytest.raises(NodeDeclarationError, match="WorkerNode declares 'hand_out' as a hook"):

        class HandsOut(WorkerNode):
            """Names an outcome as the hook that hands its job out."""

            type = "hands_out"
            worker = "library"
            hand_out = outcome("hand_out")

    assert REGISTRY.node_types["job_aggregator"] is JobAggregator
    assert REGISTRY.node_types["job_wait"] is QuickWait
    assert NodeRegistry(node_types=[LookUp]).node_types["job_wait"] is JobWait
    assert not {"job_wait", "job_aggregator"} & set(NodeRegistry().node_types)
    assert not LookUp.respond_immediately and not JobWait.respond_immediately
    look_up = next(t for t in REGISTRY.catalog().node_types if t.type == "look_up")
    assert [(e.id, e.required, e.later) for e in look_up.exits] == [
        ("started", True, False),
        ("complete", False, True),
        ("failed", False, True),
        ("cancelled", False, True),
        ("steered", False, True),
    ]


@pytest.mark.parametrize("way_out", ["timed_out", "stopped"])
def test_a_later_outcome_may_be_left_unwired_and_a_waits_exit_may_not(way_out):
    assert validate_graph(document("ask_0", "wait"), REGISTRY) == []
    unwired = document("ask_0", "wait")
    unwired["flow"]["wires"] = [w for w in unwired["flow"]["wires"] if w["exit"] != way_out]
    issues = validate_graph(unwired, REGISTRY)
    assert [(i.code, i.node_id, i.exit) for i in issues] == [("unwired_exit", "wait", way_out)]


@pytest.mark.parametrize(
    "task, fits", [("Keep {{ caller }} company.", False), ("{Hum} a tune {", True)]
)
def test_a_waits_task_is_sent_as_written_so_it_names_no_state(task, fits):
    issues = validate_graph(document("ask_0", "wait", wait={"task": task}), REGISTRY)
    assert [(i.code, i.node_id) for i in issues] == ([] if fits else [("invalid_settings", "wait")])


@pytest.mark.parametrize("ejected", [False, True])
@pytest.mark.asyncio
async def test_a_whole_call_runs_alike_designed_or_ejected(ejected):
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "wait"), ejected=ejected)
        await call.until(lambda: call.fm.current_node == "wait" and len(call.library.asked) == 2)
        call.library.release("ask_0", "ask_1")
        await call.until(lambda: call.fm.current_node == "answer")
        await call.pipeline.settle()

    assert call.pipeline.entered == ["ask_0", "ask_1", "wait", "answer"]
    assert next(p for p in call.library.asked if p["settings"]["key"] == "ask_1") == {
        "state": {"question": "q"},
        "settings": {"timeout_secs": 5.0, "tell_bot": True, "key": "ask_1", "how": "later"},
    }
    assert call.fm.state["jobs"]["ask_0"] == {
        "status": "completed",
        "response": {"found": "ask_0"},
        "error": None,
    }
    assert call.contents()[-1] == f"Answer with {found('ask_0', 'ask_1')}"
    assert call.told() == [] and len(call.llm.runs) == 2


@pytest.mark.parametrize(
    "how, stop, reached, status",
    [
        ("now", None, "done", "completed"),
        ("badly", None, "failed", "failed"),
        ("timeout", None, "failed", "failed"),
        ("ghost", None, "failed", "failed"),
        ("later", "pressed stop", "stopped", "cancelled"),
        ("later", "", "stopped", "cancelled"),
        ("gives_up", None, "stopped", "cancelled"),
        ("ghost", "by the agent", "stopped", "cancelled"),
        ("later", "by the agent", "stopped", "cancelled"),
    ],
)
@pytest.mark.asyncio
async def test_how_a_job_ended_picks_its_nodes_exit(how, stop, reached, status):
    asker = "ghost" if how == "ghost" else "ask_0"
    exits = [("complete", "done"), ("failed", "failed"), ("cancelled", "stopped")]
    quick = {"timeout_secs": 0.05} if how == "timeout" or asker == "ghost" else {}
    settings = {asker: {"how": "later" if how == "timeout" else how, **quick}}
    async with Call() as call:
        await call.start(
            document(asker, "talk", wires=[(asker, e, t) for e, t in exits], **settings)
        )
        if stop == "by the agent":
            # The ghost's worker never gets ready, so its job is never sent.
            sent = {"talk", asker} if asker != "ghost" else {"talk"}
            await call.until(lambda: sent <= {call.fm.current_node, *call.library.job_ids})
            assert await LookUp.cancel(call.fm, stop)
            assert not await LookUp.cancel(call.fm, stop)
            await call.until(lambda: asker == "ghost" or call.library.cancels == [stop])
        elif stop is not None:
            await call.until(lambda: asker in call.library.job_ids)
            job_id = call.library.job_ids[asker]
            assert await call.pipeline.worker.request_cancel_job_group(job_id, reason=stop or None)
        await call.until(lambda: call.fm.current_node == reached)
        await call.pipeline.settle()

    assert call.pipeline.entered == [asker, "talk", reached]
    assert call.fm.state["jobs"][asker]["status"] == status
    assert call.told() == []


@pytest.mark.parametrize("second", ["waits its turn", "is saved at once"])
@pytest.mark.asyncio
async def test_jobs_keeps_every_exits_job_in_whichever_order_flows_saves_them(second):
    # Both jobs' exits are taken while a slow entry holds moves up. The second waits its turn too,
    # or, taken during a function call, is saved at once and dropped for the first's move.
    gate, hold = asyncio.Event(), asyncio.Event()
    at_once = second == "is saved at once"
    path = ("ask_0", "ask_1", "talk", "slow") if at_once else ("ask_0", "ask_1", "slow")
    wires = [("ask_0", "complete", "done"), ("ask_1", "complete", "done_1")]
    async with Call() as call:
        starting = asyncio.create_task(
            call.start(document(*path, wires=wires), gate=gate, hold=hold)
        )
        if at_once:
            await starting
            await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
            await call.pipeline.user_says("go on", ["go"])
        await call.until(lambda: call.fm.current_node == "slow" and len(call.library.job_ids) == 2)
        call.library.release("ask_0")
        await call.until(lambda: ("ask_0", "complete") in call.asked)
        if at_once:
            await call.pipeline.user_says("hm", ["hold_on"])
            await call.until(lambda: call.fm.state.get("held"))
        call.library.release("ask_1")
        await call.until(lambda: ("ask_1", "complete") in call.asked)
        assert (("ask_1", "complete", True) in call.taken) == at_once
        gate.set()
        await starting
        await call.until(lambda: len([t for t in call.taken if t[1:] == ("complete", True)]) == 2)
        hold.set()
        await call.pipeline.settle()

    assert call.pipeline.entered[-1] == ("done" if at_once else "done_1")
    assert sorted(call.fm.state["jobs"]) == ["ask_0", "ask_1"]
    assert call.fm.state["job_notes"] == found("ask_0" if at_once else "ask_1")


@pytest.mark.asyncio
async def test_a_waits_record_of_a_job_never_replaces_the_one_its_own_exit_saved_since():
    # The wait decides with ask_1 running; its exit waits behind its entry, held by a handler.
    # ask_1 then completes during a function call, so its own exit is saved first.
    gate, hold = asyncio.Event(), asyncio.Event()
    wires = [("ask_1", "complete", "done_1")]
    settings = {"wait": {"wait_for": "first", "cancel_unfinished": False}}
    async with Call() as call:

        @call.fm.event_handler("on_node_entered")
        async def hold_the_entry(flow_manager, entered):
            if entered.node == "wait":
                await gate.wait()

        starting = asyncio.create_task(
            call.start(document("ask_0", "ask_1", "wait", wires=wires, **settings), hold=hold)
        )
        await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.until(lambda: ("wait", "complete") in call.asked)
        await call.pipeline.user_says("hm", ["hold_on"])
        await call.until(lambda: call.fm.state.get("held"))
        call.library.release("ask_1")
        await call.until(lambda: ("ask_1", "complete", True) in call.taken)
        assert call.fm.state["jobs"]["ask_1"] == completed("ask_1")["ask_1"]
        gate.set()
        await starting
        await call.until(lambda: ("wait", "complete", True) in call.taken)
        hold.set()
        await call.pipeline.settle()

    assert call.fm.state["job_notes"] == found("ask_0") + "\nask_1: not back yet"
    assert call.fm.state["jobs"] == completed("ask_0", "ask_1")


def test_a_record_in_jobs_only_moves_forward():
    saved = _Saved({"elsewhere": "the application's"})
    first, second, third = (
        _Job(LookUp, FlowNode("ask_0"), "Look up", True, order) for order in range(3)
    )
    # A wait's exit carries `first` running; its own exit, taken after it ends, is saved first.
    waits = saved.add([first])
    first.status, first.response = "completed", {"found": "ask_0"}
    saved.settle(saved.add([first]), True)
    assert saved.jobs["ask_0"]["status"] == "completed"
    saved.settle(waits, True)
    assert saved.jobs == {"elsewhere": "the application's", **completed("ask_0")}
    # Exits Flows doesn't take, whichever settles first, leave what was saved.
    running = saved.add([second])
    assert saved.jobs["ask_0"]["status"] == "running"
    second.status, second.response = "completed", {"found": "ask_0 again"}
    ended = saved.add([second])
    saved.settle(running, False)
    assert saved.jobs["ask_0"]["response"] == {"found": "ask_0 again"}
    saved.settle(ended, False)
    assert saved.jobs == {"elsewhere": "the application's", **completed("ask_0")}
    # A job handed out later replaces an earlier one's record, and not the other way.
    saved.settle(saved.add([third]), True)
    saved.settle(saved.add([second]), True)
    assert saved.jobs["ask_0"]["status"] == "running"
    # A job's own exit, saved after a wait's carried it running, moves its record on.
    fourth = _Job(LookUp, FlowNode("ask_1"), "Look up", True, 3)
    saved.settle(saved.add([fourth]), True)
    fourth.status = "completed"
    saved.settle(saved.add([fourth]), True)
    assert saved.jobs["ask_1"]["status"] == "completed"


@pytest.mark.asyncio
async def test_jobs_leaves_out_a_job_whose_exit_wasnt_taken():
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "talk", wires=[("ask_1", "complete", "done")]))
        await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.until(lambda: ("ask_0", "complete", False) in call.taken)
        call.library.release("ask_1")
        await call.until(lambda: call.fm.current_node == "done")
        await call.pipeline.settle()

    assert call.fm.state["jobs"] == completed("ask_1")
    assert len(call.told()) == 1 and found("ask_0") in call.told()[0]


@pytest.mark.asyncio
async def test_what_an_exit_for_jobs_saves_and_is_dropped_with_is_plain_data():
    hold, dropped = asyncio.Event(), []
    async with Call() as call:

        @call.fm.event_handler("on_exit_dropped")
        async def note(flow_manager, node, name, result):
            dropped.append(result)

        await call.start(
            document("keep_0", "talk", wires=[("keep_0", "complete", "done")]), hold=hold
        )
        await call.until(lambda: "keep_0" in call.library.job_ids and len(call.llm.runs) == 1)
        await call.pipeline.user_says("hm", ["hold_on"])
        await call.until(lambda: call.fm.state.get("held"))
        call.library.release("keep_0")
        # Taken during the function's call, so saved at once, then dropped for a move.
        await call.until(lambda: ("keep_0", "complete", True) in call.taken)
        async with asyncio.timeout(2):
            await call.fm.set_node_from_config(make_node("elsewhere"))
        await call.until(lambda: len(dropped) == 1)
        hold.set()
        await call.pipeline.settle()

    came = {"jobs": completed("keep_0"), "job_notes": found("keep_0")}
    assert dropped == [came] and type(dropped[0]) is dict
    assert call.fm.state["came"] == came and type(call.fm.state["came"]) is dict
    assert call.fm.state["came"]["jobs"] is call.fm.state["jobs"]
    del call.fm.state["hold"]
    assert json.loads(json.dumps(call.fm.state)) == call.fm.state


@pytest.mark.asyncio
async def test_a_job_whose_exit_isnt_taken_is_told_once_unless_agent_code_stopped_it():
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "talk"))
        await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.until(lambda: len(call.llm.runs) == 2)
        assert await LookUp.cancel(call.fm, "not needed")
        await call.until(lambda: ("ask_1", "cancelled", False) in call.taken)
        await call.pipeline.settle()

    assert len(call.told()) == 1 and found("ask_0") in call.told()[0]
    assert call.library.cancels == ["not needed"] and len(call.llm.runs) == 2


@pytest.mark.asyncio
async def test_a_job_agent_code_cancels_takes_its_exit_once():
    # Its move waits behind a slow entry while its job ends on the bus.
    gate = asyncio.Event()
    async with Call() as call:
        wires = [("ask_0", "cancelled", "stopped")]
        starting = asyncio.create_task(
            call.start(document("ask_0", "slow", wires=wires), gate=gate)
        )
        await call.until(lambda: call.fm.current_node == "slow" and "ask_0" in call.library.job_ids)
        cancelling = asyncio.create_task(LookUp.cancel(call.fm, "not needed"))
        await call.until(lambda: "ask_0" in call.over)
        gate.set()
        async with asyncio.timeout(2):
            assert await cancelling
            await starting
        await call.until(lambda: call.fm.current_node == "stopped")
        await call.pipeline.settle()

    assert call.asked.count(("ask_0", "cancelled")) == 1
    assert call.pipeline.entered == ["ask_0", "slow", "stopped"]
    assert call.fm.state["jobs"]["ask_0"]["status"] == "cancelled"


@pytest.mark.parametrize("answered", ["ask_0", "ask_1"])
@pytest.mark.asyncio
async def test_agent_code_cancels_every_job_even_one_whose_answer_is_in(answered):
    # Cancelled from the requester's own hook: the answer is in, and not yet read.
    gate, cancelling = asyncio.Event(), []
    exits = [("cancelled", "stopped"), ("complete", "done")]
    wires = [(f"ask_{i}", e, f"{t}_{i}") for i in (0, 1) for e, t in exits]
    async with Call() as call:

        async def on_job_completed(_):
            if not cancelling:
                cancelling.append(asyncio.create_task(LookUp.cancel(call.fm, "not needed")))

        call.pipeline.worker.on_job_completed = on_job_completed
        starting = asyncio.create_task(
            call.start(document("ask_0", "ask_1", "slow", wires=wires), gate=gate)
        )
        await call.until(lambda: call.fm.current_node == "slow" and len(call.library.job_ids) == 2)
        call.library.release(answered)
        await call.until(lambda: answered in call.over)
        gate.set()
        async with asyncio.timeout(2):
            assert await cancelling[0]
            await starting
        await call.until(lambda: call.fm.current_node == "stopped_1")
        await call.pipeline.settle()

    assert [a for a in call.asked if a[1] != "started"] == [
        ("ask_0", "cancelled"),
        ("ask_1", "cancelled"),
    ]
    assert {k: v["status"] for k, v in call.fm.state["jobs"].items()} == dict.fromkeys(
        ["ask_0", "ask_1"], "cancelled"
    )


@pytest.mark.asyncio
async def test_a_wait_one_cancelled_job_leads_to_leaves_the_next_its_own_exit():
    wires = [("ask_0", "cancelled", "wait"), ("ask_1", "cancelled", "stopped_1")]
    wires += [("wait", "complete", "after")]
    wires += [("wait", way_out, "sorry") for way_out in ("timed_out", "failed", "stopped")]
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "talk", wires=wires))
        await call.until(lambda: call.fm.current_node == "talk" and len(call.library.job_ids) == 2)
        async with asyncio.timeout(2):
            assert await LookUp.cancel(call.fm)
        await call.until(lambda: call.fm.current_node == "stopped_1")
        await call.pipeline.settle()

    assert call.pipeline.entered == ["ask_0", "ask_1", "talk", "wait", "after", "stopped_1"]
    assert [a for a in call.asked if a[1] != "started"] == [
        ("ask_0", "cancelled"),
        ("wait", "complete"),
        ("ask_1", "cancelled"),
    ]


@pytest.mark.parametrize("function, reached", [("change_it", "steered"), ("never_mind", "stopped")])
@pytest.mark.asyncio
async def test_the_llm_steers_or_stops_a_job_from_a_function(function, reached):
    wires = [("ask_0", "steered", "steered"), ("ask_0", "cancelled", "stopped")]
    async with Call() as call:
        await call.start(document("ask_0", "talk", wires=wires))
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        await call.pipeline.user_says("hm", [function])
        await call.until(lambda: call.fm.current_node == reached)
        await call.pipeline.settle()

    # The move waits for the function's result: one run calls it, one replies where it leads.
    assert call.told() == [] and len(call.llm.runs) == 3
    messages = call.pipeline.context.get_messages()
    result = next(
        i for i, m in enumerate(messages) if str(m.get("tool_call_id")).startswith(function)
    )
    assert call.contents().index(f"{reached}.") > result
    if function == "change_it":
        assert call.pipeline.result_of("change_it") == {"changed": True}
        assert call.library.inputs == [{"change": "brakes, not gears"}]
        assert call.fm.state["steered"] == "brakes, not gears"
    else:
        assert call.library.cancels == ["the caller changed their mind"]


@pytest.mark.asyncio
async def test_the_llm_stops_the_job_a_wait_holds_from_a_function():
    async with Call() as call:
        await call.start(document("ask_0", "wait"))
        await call.until(lambda: call.fm.current_node == "wait" and len(call.llm.runs) == 1)
        await call.pipeline.user_says("never mind", ["never_mind"])
        await call.until(lambda: call.fm.current_node == "sorry")
        await call.pipeline.settle()

    # The wait leaves after the function's result: one run calls it, one replies.
    assert [t for t in call.taken if t[0] == "wait"] == [("wait", "failed", True)]
    assert call.told() == [] and len(call.llm.runs) == 3
    assert call.fm.state["job_notes"] == "ask_0: stopped before it answered"


WAITS = {
    "all": (("ask_0", "ask_1", "wait"), {}),
    "timeout": (("ask_0", "ask_1", "wait"), {"wait": {"timeout_secs": 0.05}}),
    # ask_0 is back, and told, before the call reaches the wait.
    "first": (("ask_0", "ask_1", "talk", "wait"), {"ask_0": NOW, "wait": {"wait_for": "first"}}),
    "nothing running": (("ask_0", "talk", "wait"), {"ask_0": NOW}),
}


@pytest.mark.parametrize("mode", list(WAITS))
@pytest.mark.asyncio
async def test_a_wait_waits_for_the_jobs_running_as_the_call_arrives(mode):
    path, settings = WAITS[mode]
    async with Call() as call:
        await call.start(document(*path, **settings))
        if "talk" in path:
            await call.until(lambda: len(call.told()) == 1 and call.fm.current_node == "talk")
            await call.pipeline.user_says("go on", ["go"])
        if mode in ("all", "first"):
            await call.until(
                lambda: call.fm.current_node == "wait" and "ask_1" in call.library.job_ids
            )
            await call.pipeline.settle()
            assert call.fm.current_node == "wait"
            call.library.release("ask_0", "ask_1")
        await call.until(lambda: call.fm.current_node in ("answer", "sorry"))
        await call.pipeline.settle()

    waited = any(c.startswith("Something is being looked up") for c in call.contents())
    notes = {
        "all": found("ask_0", "ask_1"),
        "first": found("ask_1"),
        "timeout": "ask_0: not back yet\nask_1: not back yet",
        "nothing running": "Nothing came back.",
    }
    assert call.fm.state["job_notes"] == notes[mode]
    assert call.fm.current_node == ("sorry" if mode == "timeout" else "answer")
    assert waited == (mode != "nothing running")
    assert call.library.cancels == (["no longer waited for"] * 2 if mode == "timeout" else [])


FAST = {"timeout_secs": 0.05}
STOPPING = {
    # The first wait gives up on ask_0 and moves on, while ask_0's cancel is on its way.
    "a retry": (("ask_0", "wait", "ask_2", "wait_2"), ("wait", "timed_out", "ask_2"), "wait", 2),
    "a wait": (("ask_0", "wait", "wait_2"), ("wait", "timed_out", "wait_2"), "wait", 1),
    # The agent's code stops a job whose worker never gets ready.
    "agent code": (("ghost", "talk", "wait_2"), ("talk", "go", "wait_2"), "ghost", 0),
}


@pytest.mark.parametrize("case", list(STOPPING))
@pytest.mark.asyncio
async def test_a_wait_doesnt_wait_for_a_job_something_is_stopping(case):
    path, wire, fast, waited = STOPPING[case]
    async with Call() as call:
        await call.start(document(*path, wires=[wire], **{fast: FAST}))
        if "talk" in path:
            await call.until(lambda: call.fm.current_node == "talk")
            assert await LookUp.cancel(call.fm)
            await call.pipeline.user_says("go on", ["go"])
        await call.until(lambda: call.fm.current_node in ("wait_2", "answer"))
        call.library.release("ask_2")
        await call.until(lambda: call.fm.current_node in ("answer", "sorry"))
        await call.pipeline.settle()

    waits = [c for c in call.contents() if c.startswith("Something is being looked up")]
    assert call.fm.current_node == "answer" and len(waits) == waited
    assert call.fm.state["job_notes"] == (
        found("ask_2") if "ask_2" in path else "Nothing came back."
    )


@pytest.mark.asyncio
async def test_a_job_back_after_the_wait_decided_is_told_once():
    hold = asyncio.Event()
    settings = {"wait": {"wait_for": "first", "cancel_unfinished": False}}
    async with Call() as call:
        call.llm.script.append(["hold_on"])
        await call.start(document("ask_0", "ask_1", "wait", **settings), hold=hold)
        await call.until(lambda: call.fm.state.get("held") and len(call.library.job_ids) == 2)
        call.library.release("ask_0")
        await call.until(lambda: ("wait", "complete", True) in call.taken)
        call.library.release("ask_1")
        await call.until(lambda: ("ask_1", "complete", False) in call.taken)
        hold.set()
        await call.until(lambda: call.fm.current_node == "answer")
        await call.pipeline.settle()

    assert (
        call.fm.state["job_notes"]
        == "ask_0: " + json.dumps({"found": "ask_0"}) + "\nask_1: not back yet"
    )
    assert len(call.told()) == 1 and found("ask_1") in call.told()[0]


@pytest.mark.asyncio
async def test_a_job_back_during_a_function_call_is_answered_with_its_result():
    hold = asyncio.Event()
    async with Call() as call:
        await call.start(document("ask_0", "talk"), hold=hold)
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        await call.pipeline.user_says("hm", ["hold_on"])
        await call.until(lambda: call.fm.state.get("held"))
        call.library.release("ask_0")
        await call.until(lambda: len(call.told()) == 1)
        await call.pipeline.settle()
        # Told, with no LLM run of its own while the call is in progress.
        assert len(call.llm.runs) == 2
        hold.set()
        await call.until(lambda: len(call.llm.runs) == 3)
        await call.pipeline.settle()

    assert len(call.llm.runs) == 3 and found("ask_0") in call.told()[0]


@pytest.mark.asyncio
async def test_a_move_flows_drops_is_told_once():
    hold = asyncio.Event()
    async with Call() as call:
        await call.start(
            document("ask_0", "talk", wires=[("ask_0", "complete", "done")]), hold=hold
        )
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        await call.pipeline.user_says("hm", ["hold_on"])
        await call.until(lambda: call.fm.state.get("held"))
        call.library.release("ask_0")
        await call.until(lambda: ("ask_0", "complete", True) in call.taken)
        async with asyncio.timeout(2):
            await call.fm.set_node_from_config(make_node("elsewhere"))
        await call.until(lambda: len(call.told()) == 1)
        await call.pipeline.settle()
        # It rides the LLM run of the node change that dropped the move.
        assert len(call.llm.runs) == 3
        hold.set()
        await call.pipeline.settle()

    assert call.pipeline.entered == ["ask_0", "talk", "elsewhere"]
    assert len(call.told()) == 1 and found("ask_0") in call.told()[0]


@pytest.mark.asyncio
async def test_a_dropped_move_of_a_wait_tells_nothing_of_a_job_that_doesnt_tell_the_bot():
    hold = asyncio.Event()
    async with Call() as call:
        call.llm.script.append(["hold_on"])
        await call.start(document("ask_0", "wait", ask_0={"tell_bot": False}), hold=hold)
        await call.until(lambda: call.fm.state.get("held") and "ask_0" in call.library.job_ids)
        call.library.release("ask_0")
        await call.until(lambda: ("wait", "complete", True) in call.taken)
        async with asyncio.timeout(2):
            await call.fm.set_node_from_config(make_node("elsewhere"))
        await call.pipeline.settle()
        hold.set()
        await call.pipeline.settle()

    assert call.told() == [] and call.fm.state["job_notes"] == found("ask_0")


@pytest.mark.asyncio
async def test_leaving_a_wait_never_waits_on_a_worker():
    gate = asyncio.Event()
    async with Call() as call:
        await call.start(document("ask_0", "wait", wires=[("wait", "stopped", "never_mind")]))
        await call.until(lambda: call.fm.current_node == "wait" and len(call.llm.runs) == 1)
        cancel = call.pipeline.worker.cancel_job_group

        async def slowly(job_id, *, reason=None):
            await gate.wait()
            await cancel(job_id, reason=reason)

        call.pipeline.worker.cancel_job_group = slowly
        await call.pipeline.user_says("I'd rather not wait", ["stop_waiting"])
        await call.until(lambda: call.fm.current_node == "never_mind")
        assert call.library.cancels == []
        gate.set()
        await call.until(lambda: call.library.cancels == ["no longer waited for"])
        await call.pipeline.settle()

    assert call.pipeline.result_of("stop_waiting")["job_notes"] == "ask_0: not back yet"
    assert call.fm.state["job_notes"] == "ask_0: not back yet"
    # The move waited for the function's result: one reply, at never_mind.
    assert call.told() == [] and len(call.llm.runs) == 3


@pytest.mark.parametrize("last", ["answers", "is stopped"])
@pytest.mark.asyncio
async def test_an_aggregator_tells_what_came_back_in_one_message_and_one_turn(last):
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "gather", "talk", gather={"window_secs": 5}))
        await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.until(lambda: "ask_0" in call.over)
        if last == "answers":
            call.library.release("ask_1")
        else:
            await call.pipeline.worker.request_cancel_job_group(call.library.job_ids["ask_1"])
        # The window is longer than `until` waits: it closes as the last job ends.
        await call.until(lambda: len(call.told()) == 1)
        await call.pipeline.settle()

    second = (
        "stopped before it answered" if last == "is stopped" else json.dumps({"found": "ask_1"})
    )
    assert call.told()[0].endswith(f"{found('ask_0')}\nask_1: {second}")
    assert len(call.llm.runs) == 2 and call.fm.current_node == "talk"


@pytest.mark.asyncio
async def test_a_job_back_during_its_nodes_entry_still_leaves_by_started_first():
    async with Call() as call:

        @call.fm.event_handler("on_node_entered")
        async def hold_the_entry(flow_manager, entered):
            if entered.node == "ask_0":
                await call.until(lambda: ("ask_0", "complete") in call.asked)

        await call.start(
            document("ask_0", "talk", wires=[("ask_0", "complete", "done")], ask_0={"how": "now"})
        )
        await call.until(lambda: call.fm.current_node == "done")

    assert call.pipeline.entered == ["ask_0", "talk", "done"]


@pytest.mark.asyncio
async def test_what_came_back_as_the_call_leaves_a_wait_rides_the_next_nodes_llm_run():
    async with Call() as call:
        await call.start(document("ask_0", "ask_1", "wait"))
        await call.until(lambda: len(call.library.job_ids) == 2 and len(call.llm.runs) == 1)
        call.library.release("ask_0")
        await call.until(lambda: "ask_0" in call.over)
        async with asyncio.timeout(2):
            await call.fm.set_node_from_config(make_node("elsewhere"))
        await call.until(lambda: len(call.llm.runs) == 2)
        await call.until(lambda: call.library.cancels == ["no longer waited for"])
        await call.pipeline.settle()

    assert call.contents()[-2:] == ["elsewhere", call.told()[0]] and len(call.told()) == 1
    assert found("ask_0") in call.told()[0] and len(call.llm.runs) == 2


@pytest.mark.asyncio
async def test_the_session_ending_ends_what_jobs_would_do():
    wires = [("ask_0", "cancelled", "stopped"), ("ask_0", "complete", "done")]
    async with Call() as call:
        await call.start(document("ask_0", "talk", wires=wires))
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        # A bot's call ends as its pipeline does, before the runner stops other workers.
        await call.pipeline.worker.cancel()
        await call.until(call.pipeline.worker.has_finished)
        await REGISTRY["look_up.hand_out"](
            call.fm, FlowNode("ask_9", data={"settings": {"key": "ask_9"}})
        )

    assert call.fm.current_node == "talk" and call.told() == [] and len(call.llm.runs) == 1
    assert [name for _, name in call.asked] == ["started", "started"]
    assert list(call.library.job_ids) == ["ask_0"] and call.over == ["ask_0"]
    manager, call = weakref.ref(call.fm), None
    gc.collect()
    assert manager() is None


@pytest.mark.asyncio
async def test_a_job_back_after_the_call_moved_to_another_flow_is_told_there():
    there = {
        "format": "1",
        "flow": graph(
            {"start": "start", "there": ("task", {"task": "There."})}, ("start", "next", "there")
        ),
    }
    async with Call() as call:
        await call.start(document("ask_0", "talk", wires=[("ask_0", "complete", "done")]))
        await call.until(lambda: "ask_0" in call.library.job_ids and len(call.llm.runs) == 1)
        async with asyncio.timeout(2):
            await call.fm.set_flow(Flow(export_flow_config(there, REGISTRY), handlers=REGISTRY))
        await call.until(lambda: len(call.llm.runs) == 2)
        call.library.release("ask_0")
        await call.until(lambda: len(call.llm.runs) == 3)
        await call.pipeline.settle()

    assert call.pipeline.entered == ["ask_0", "talk", "there"]
    assert ("ask_0", "complete", False) in call.taken
    assert len(call.told()) == 1 and call.contents()[-1] == call.told()[0]
