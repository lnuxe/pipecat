#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A NodeRegistry: node types, the code behind them, and Flows' handlers."""

import asyncio
import types
from collections.abc import Sequence
from typing import Any

import pytest

from pipecat.flows import Flow, FlowConfig
from pipecat.flows.graph import (
    FlowConfigNode,
    GoToFlowNode,
    Node,
    NodeCatalog,
    NodeDeclarationError,
    NodeDisplay,
    NodeRegistry,
    NodeSettings,
    StartNode,
    TaskNode,
    Transition,
    function,
    outcome,
    setting,
    transition,
)
from tests.flows_graph_helpers import (
    TOY,
    Ask,
    Look,
    MarkA,
    MarkB,
    call,
    help_me,
    lookup,
    make_manager,
    ring_bell,
)

CORE = ["start", "node", "task", "end", "return", "subflow", "go_to_flow"]


def node_type(name: str, base: type[Node] = Node, **namespace: Any) -> type[Node]:
    """A node type made on the fly, of type ``name``, in a class named ``<Name>Type``."""
    body = {"__doc__": f"A {name}.", "__module__": __name__, "type": name, **namespace}
    return types.new_class(f"{name.title()}Type", (base,), exec_body=lambda ns: ns.update(body))


def test_core_node_types_come_first_in_every_registry():
    assert list(NodeRegistry().node_types) == CORE
    assert list(TOY.node_types) == [*CORE, "ask", "look", "mark_a", "mark_b"]
    assert TOY.inputs == {"caller": "The caller's name."}


def test_a_node_type_is_replaced_by_its_subclass_in_place():
    task, ask = node_type("task", TaskNode), node_type("ask", Ask)
    registry = NodeRegistry(node_types=[Ask, task, ask], functions=[lookup])
    assert list(registry.node_types) == [*CORE, "ask"]
    assert registry.node_types["task"] is task and registry.node_types["ask"] is ask


def test_node_types_bring_their_companions_unless_a_subclass_is_registered():
    helper = node_type("helper")
    more = node_type("more", _companions=(helper,))
    needy = node_type("needy", _companions=(more, helper))
    assert list(NodeRegistry(node_types=[needy]).node_types)[-3:] == ["needy", "more", "helper"]
    mine = node_type("helper", helper)
    registry = NodeRegistry(node_types=[needy, mine])
    assert list(registry.node_types)[-3:] == ["needy", "helper", "more"]
    assert registry.node_types["helper"] is mine


class One(NodeSettings):
    days: int = 1


class Two(NodeSettings):
    days: int = 2


async def note(flow_manager: Any, settings: "Settings"):  # noqa: F821
    """Note the days, as the node type declaring this reads its Settings."""


def noting(name: str, settings: type[NodeSettings]) -> type[Node]:
    return node_type(name, Settings=settings, note=function("note", implementation=note))


def test_one_function_node_types_resolve_alike_is_one_callable():
    registry = NodeRegistry(node_types=[noting("a", One), noting("b", One)])
    assert registry["note"].__annotations__["settings"] is One


async def other(flow_manager: Any):
    """Do something else."""


async def bell(action: dict, flow_manager: Any) -> None:
    """Ring a bell."""


async def settled(flow_manager: Any, settings: Ask.Settings):
    """Read a node type's settings."""


class Maybe(NodeSettings):
    more: list[Transition] | None = None


class Listed(NodeSettings):
    calls: Sequence[FlowConfigNode.Settings.Function] = ()


def acting(**listed: Any) -> type[Node]:
    return node_type("x", **{f"{when}_actions": [action] for when, action in listed.items()})


REFUSED = [
    ("isn't a node type: a Node subclass with a type", {"node_types": [Node]}),
    ("TaskType is called 'task', as TaskNode is", {"node_types": [node_type("task")]}),
    (
        "is of kind 'entry', so it subclasses StartNode",
        {"node_types": [node_type("go", kind="entry")]},
    ),
    (
        "isn't a Flows node, so it has no functions",
        {"node_types": [node_type("start", StartNode, f=function("f", implementation=other))]},
    ),
    (
        "XType needs Look, but LookType is called 'look' and doesn't subclass it",
        {"node_types": [node_type("look"), node_type("x", _companions=(Look,))]},
    ),
    ("offers 'lookup', which isn't one of the registry's functions", {"node_types": [Ask]}),
    ("function 'lookup' is given without its code", {"functions": [function("lookup")]}),
    ("two of the functions are called 'lookup'", {"functions": [lookup, lookup]}),
    ("function 'ring_bell' isn't a Flows direct function", {"functions": [ring_bell]}),
    (
        "'answer' is two callables, in the registry's functions and in node type 'ask'",
        {"node_types": [Ask], "functions": [lookup, function("answer", implementation=other)]},
    ),
    (
        "'bell' is two callables, in the registry's functions and in the actions",
        {"functions": [function("bell", implementation=other)], "actions": [bell]},
    ),
    (
        "'note' is one function with settings annotated differently, in node type 'a' and in "
        "node type 'b'",
        {"node_types": [noting("a", One), noting("b", Two)]},
    ),
    ("global function 'lookup' is offered at every node", {"global_functions": [lookup]}),
    ("can't take one type's settings", {"global_functions": [settled]}),
    (
        "node type 'x' offers 'lookup', but it reads Ask.Settings, which NodeSettings doesn't "
        "subclass",
        {
            "node_types": [node_type("x", lookup=function(edge=True))],
            "functions": [function("lookup", edge=True, implementation=settled)],
        },
    ),
    ("setting Maybe.more holds transitions", {"node_types": [node_type("x", Settings=Maybe)]}),
    ("setting Listed.calls holds", {"node_types": [node_type("x", Settings=Listed)]}),
    (
        "node type 'ask' offers 'lookup', which is a global function",
        {"node_types": [Ask], "global_functions": [function("lookup", implementation=other)]},
    ),
    (
        "actions name ring, which none",
        {"node_types": [acting(pre={"type": "b", "handler": "ring"})]},
    ),
    ("actions name notify, which none", {"node_types": [acting(post={"type": "notify"})]}),
    ("input 'settings' isn't a state key", {"inputs": {"settings": "Mine."}}),
    ("input 'a.b' isn't a state key", {"inputs": {"a.b": "Nested."}}),
]


@pytest.mark.parametrize("problem, given", REFUSED, ids=[row[0] for row in REFUSED])
def test_a_registry_refuses_what_flows_couldnt_run(problem, given):
    with pytest.raises(NodeDeclarationError) as raised:
        NodeRegistry(**given)
    assert problem in str(raised.value)


def test_a_registry_is_a_read_only_mapping_of_names_to_code():
    assert dict(TOY) == {
        "lookup": lookup.implementation,
        "help_me": help_me,
        "ring_bell": ring_bell,
        "answer": Ask.answer.bound,
        "check": Ask.check.bound,
        "go_to_flow.go": GoToFlowNode.go.bound,
        "look.look": Look.look.bound,
        "look.leave": Look.leave.bound,
        "mark_a.mark": MarkA.hooks[0].bound,
        "mark_b.mark": MarkB.hooks[0].bound,
    }
    assert TOY.get("start_over") is None and len(TOY) == 10
    with pytest.raises(TypeError):
        TOY["lookup"] = help_me  # type: ignore[index]
    with pytest.raises(TypeError):
        TOY.node_types["ask"] = Ask  # type: ignore[index]


def flow(nodes: dict[str, Any], **fields: Any) -> Flow:
    config = {"initial_node": next(iter(nodes)), "nodes": nodes, **fields}
    return Flow(FlowConfig.model_validate(config), handlers=TOY)


def task(text: str, **fields: Any) -> dict[str, Any]:
    return {"task_messages": [{"role": "developer", "content": text}], **fields}


@pytest.mark.asyncio
async def test_a_flow_finds_its_code_in_a_registry():
    ask = task(
        "Ask about brakes.",
        data={"type": "ask", "settings": {"topic": "brakes"}},
        functions=[{"name": "answer", "save": ["answer"]}, {"name": "lookup"}],
        on_enter=["mark_a.mark", "mark_b.mark"],
        pre_actions=[{"type": "bell", "handler": "ring_bell", "times": 2}],
    )
    flow_manager = make_manager()
    async with asyncio.timeout(1):
        await flow_manager.initialize(flow({"ask": ask}, global_functions=[{"name": "help_me"}]))
    assert flow_manager.state == {"marks": ["mark_a", "mark_b"], "rung": 2}
    assert await call(flow_manager, "answer", text="yes") == {"answer": "yes", "topic": "brakes"}
    assert await call(flow_manager, "help_me") == {"help": "anything"}
    assert flow_manager.state["answer"] == "yes"


def test_core_node_types_fill_in_their_flows_fields():
    filled = TaskNode._flows_fields(TaskNode.Settings(task="Ask about {{ bike }}."))
    assert filled["task_messages"] == [{"role": "developer", "content": "Ask about {{ bike }}."}]
    assert filled["role_message"] is None
    given = TaskNode.Settings(task="t", role="Be kind.")
    assert TaskNode._flows_fields(given)["role_message"] == "Be kind."
    fields = {
        "task_messages": [{"role": "system", "content": "Hi."}],
        "role_message": None,
        "pre_actions": [{"type": "bell", "handler": "ring_bell", "model": "m"}],
        "post_actions": [{"type": "end_conversation"}],
        "respond_immediately": False,
        "context_strategy": "reset",
    }
    assert FlowConfigNode._flows_fields(FlowConfigNode.Settings.model_validate(fields)) == fields


TRANSITION = {"name": "on", "description": "On."}
ASK_EXITS = ["start_over", "lookup", "answer", "check:true", "check:false", "check:default"]
RESOLVED = [
    ("start", {}, "entry", ["next"], []),
    ("return", {}, "boundary", [], []),
    ("subflow", {"subflow": "verify"}, "subflow", ["return"], []),
    ("task", {"task": "t", "transitions": [TRANSITION]}, "node", ["on"], ["on"]),
    ("ask", {}, "node", ASK_EXITS, ["start_over", "lookup", "answer", "check"]),
    ("look", {}, "node", ["found", "gone"], []),
]


@pytest.mark.parametrize("node_type, settings, kind, exits, functions", RESOLVED)
def test_graph_rules_see_a_node_through_its_type_and_settings(
    node_type, settings, kind, exits, functions
):
    resolved = TOY._view.resolve(node_type, settings)
    assert resolved is not None and not resolved.problems
    assert (resolved.kind, [e.id for e in resolved.exits]) == (kind, exits)
    assert list(resolved.functions) == functions
    assert resolved.subflow == settings.get("subflow")


def test_graph_rules_see_what_a_node_names_that_the_registry_lacks():
    view = TOY._view
    node = view.resolve(
        "node",
        {
            "functions": [
                {"name": "lookup"},
                {**TRANSITION, "transition_only": True},
                {"name": "ring_bell"},
            ],
            "pre_actions": [{"type": "bell", "handler": "ring"}, {"type": "notify"}],
        },
    )
    assert node is not None
    assert [(e.id, e.required) for e in node.exits] == [("lookup", False), ("on", True)]
    assert (node.unknown_functions, node.unknown_actions) == (("ring_bell",), ("ring", "notify"))
    assert view.resolve("ask", {"tries": 0}).problems == (  # type: ignore[union-attr]
        "tries: Input should be greater than or equal to 1",
    )
    assert view.resolve("task", {"task": "{{ settings.role }}"}).problems == (  # type: ignore[union-attr]
        "a prompt names {{ settings.role }} once its settings are filled in, which Flows "
        "would look up in its state",
    )
    assert view.resolve("nope", {}) is None and list(view.global_functions()) == ["help_me"]


def test_graph_rules_see_a_function_a_node_cant_hand_its_settings():
    node = NodeRegistry(functions=[settled])._view.resolve(
        "node", {"functions": [{"name": "settled"}]}
    )
    assert node is not None and node.problems == (
        "function 'settled' reads Ask.Settings, which FlowConfigNode.Settings doesn't subclass",
    )


class Pick(Node):
    """Picks a size."""

    type = "pick"
    display = NodeDisplay(title="Pick")
    start_over = transition("start_over", "Start over.")
    picked = outcome("picked", later=True, save=["size"], save_as="pick")

    class Settings(NodeSettings):
        """How to pick."""

        size: str = setting("s", title="Size", choices={"s": "Small", "m": "Medium"})
        count: int = setting(1, title="Count", description="How many.", min=1, max=3)
        more: list[Transition] = setting([], title="More")

    @function(field="size", cases={"s": "small"}, default="other", save_as="size")
    async def choose(flow_manager: Any, size: str):
        """Choose a size.

        Args:
            size: The size.
        """
        return {"size": size}


NO_SAVE = {"later": False, "save": []}


def parameters(**properties: str) -> dict[str, Any]:
    described = {name: {"type": "string", "description": text} for name, text in properties.items()}
    return {"type": "object", "properties": described, "required": list(properties)}


def test_a_catalog_says_what_each_node_type_is_and_what_its_nodes_can_name():
    registry = NodeRegistry(
        node_types=[Pick],
        functions=[lookup],
        actions=[ring_bell],
        global_functions=[help_me],
        inputs={"caller": "The caller's name."},
    )
    catalog = registry.catalog().model_dump(mode="json", exclude_none=True)
    *core, pick = catalog.pop("node_types")
    assert [
        (t["type"], t["kind"], [e["id"] for e in t["exits"]], t["exit_settings"]) for t in core
    ] == [
        ("start", "entry", ["next"], {}),
        ("node", "node", [], {"functions": "functions"}),
        ("task", "node", [], {"transitions": "transitions"}),
        ("end", "node", [], {}),
        ("return", "boundary", [], {}),
        ("subflow", "subflow", ["return"], {}),
        ("go_to_flow", "node", ["unreachable"], {}),
    ]
    assert pick.pop("settings")["properties"] == {
        "size": {
            "default": "s",
            "oneOf": [{"const": "s", "title": "Small"}, {"const": "m", "title": "Medium"}],
            "title": "Size",
            "type": "string",
        },
        "count": {
            "default": 1,
            "description": "How many.",
            "maximum": 3,
            "minimum": 1,
            "title": "Count",
            "type": "integer",
        },
        "more": {
            "default": [],
            "items": {"$ref": "#/$defs/Transition"},
            "title": "More",
            "type": "array",
        },
    }
    choose = {"function": "choose", "required": False, **NO_SAVE}
    assert pick == {
        "type": "pick",
        "kind": "node",
        "description": "Picks a size.",
        "display": {"title": "Pick"},
        "exits": [
            {"id": "start_over", "function": "start_over", "required": True, **NO_SAVE},
            {"id": "choose:s", "label": "small", "case": "s", **choose},
            {"id": "choose:default", "label": "other", **choose},
            {"id": "picked", "required": False, "later": True, "save": ["size"], "save_as": "pick"},
        ],
        "exit_settings": {"more": "transitions"},
        "functions": [
            {
                "name": "start_over",
                "kind": "transition_only",
                "description": "Start over.",
                "parameters": parameters(),
                "save": [],
                "exits": [],
            },
            {
                "name": "choose",
                "kind": "branch",
                "description": "Choose a size.",
                "parameters": parameters(size="The size."),
                "save": [],
                "save_as": "size",
                "exits": [],
            },
        ],
    }
    found = {"id": "lookup", "label": "found", "function": "lookup", "required": False}
    assert catalog == {
        "format": "1",
        "functions": [
            {
                "name": "lookup",
                "kind": "edge",
                "description": "Look a record up.",
                "parameters": parameters(query="What to look for."),
                "save": [],
                "exits": [{**found, **NO_SAVE}],
            }
        ],
        "global_functions": [
            {
                "name": "help_me",
                "kind": "node",
                "description": "Say what you can do.",
                "parameters": parameters(),
                "save": [],
                "exits": [],
            }
        ],
        "actions": [{"name": "ring_bell", "description": "Ring the shop's bell."}],
        "inputs": {"caller": "The caller's name."},
    }


def test_a_catalog_comes_back_from_its_json():
    catalog = TOY.catalog()
    for node_type in catalog.node_types:
        assert node_type.settings == TOY.node_types[node_type.type].Settings.model_json_schema()
    for text in (catalog.model_dump_json(), catalog.model_dump_json(exclude_none=True)):
        assert NodeCatalog.model_validate_json(text) == catalog
