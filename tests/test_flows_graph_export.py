#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Exporting a graph as a plain FlowConfig, and running it with no graph at all."""

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

import pipecat.flows
import pipecat.flows.graph
from pipecat.flows import Flow, FlowConfig, NodeData
from pipecat.flows.graph import (
    GraphError,
    NodeRegistry,
    export_flow_config,
    function,
    validate_graph,
)
from tests.flows_graph_helpers import (
    CHECK_ID,
    HELLO,
    TOY,
    Ask,
    Look,
    MarkA,
    MarkB,
    help_me,
    lookup,
    ring_bell,
    sample,
)


def task(content: str) -> list[dict[str, str]]:
    return [{"role": "developer", "content": content}]


def named(name: str, description: str, to: str) -> dict[str, Any]:
    return {"name": name, "transition_only": True, "description": description, "transition_to": to}


EXPECTED = {
    "id": "front",
    "initial_node": "hello",
    "nodes": {
        "hello": {
            "task_messages": task("Greet {{ caller }} and ask what they need."),
            "role_message": "You answer the phone for a bike shop.",
            "functions": [
                named("question", "The caller has a question.", "ask"),
                named("record", "The caller wants their record.", "verify_first"),
            ],
            "data": {"type": "task", "settings": HELLO},
        },
        "ask": {
            "task_messages": task("Ask the caller about brakes."),
            "functions": [
                named("start_over", "The caller is done with brakes.", "hello"),
                {"name": "lookup"},
                {"name": "answer", "save": ["answer"], "transition_to": "verify_again"},
                {
                    "name": "check",
                    "transition_to": {
                        "field": "sure",
                        "cases": {"true": "bye"},
                        "default": "hello",
                    },
                },
            ],
            "data": {"type": "ask", "settings": {"topic": "brakes", "tries": 2}},
        },
        "verify_first": {"flow": "verify", "return_to": "look"},
        "verify_again": {"flow": "verify", "return_to": "bye"},
        "look": {
            "task_messages": task("Tell the caller what was found."),
            "on_enter": ["look.look"],
            "on_leave": ["look.leave"],
            "exits": {
                "found": {"transition_to": "ask", "save_as": "found"},
                "gone": {"later": True},
            },
            "data": {"type": "look", "settings": {}},
        },
        "bye": {
            "task_messages": task("Say this and nothing else: Goodbye."),
            "post_actions": [{"type": "end_conversation"}],
            "data": {"type": "end", "settings": {"text": "Goodbye."}},
        },
    },
    "flows": {
        "verify": {
            "initial_node": "check_id",
            "nodes": {
                "check_id": {
                    "task_messages": task("Ask for the caller's name."),
                    "functions": [
                        {"name": "lookup", "transition_to": "return"},
                        named("named", "The caller gave their name.", "return"),
                    ],
                    "pre_actions": [{"type": "bell", "handler": "ring_bell", "model": "loud"}],
                    "data": {
                        "type": "node",
                        "settings": {
                            **CHECK_ID,
                            "functions": [
                                {"name": "lookup", "transition_only": False, "description": None},
                                CHECK_ID["functions"][1],
                            ],
                            "role_message": None,
                            "post_actions": [],
                            "respond_immediately": True,
                            "context_strategy": None,
                        },
                    },
                },
            },
        },
    },
    "global_functions": [{"name": "help_me"}],
    "inputs": ["caller"],
}


def dumped(config: FlowConfig) -> dict[str, Any]:
    return config.model_dump(mode="json", exclude_unset=True)


def test_a_graph_exports_as_the_flow_config_it_is_a_drawing_of():
    assert dumped(export_flow_config(sample(), TOY)) == EXPECTED


def ask_function(config: FlowConfig, name: str) -> dict[str, Any]:
    functions = dumped(config)["nodes"]["ask"]["functions"]
    return next(f for f in functions if f["name"] == name)


@pytest.mark.parametrize(
    "unwired, check",
    [
        (["check:true"], {"name": "check", "transition_to": "hello"}),
        (["check:true", "check:default"], {"name": "check"}),
    ],
)
def test_a_branch_leads_only_where_its_wires_do(unwired, check):
    document = sample()
    wires = document["flow"]["wires"]
    wires[:] = [w for w in wires if (w["source"], w["exit"]) not in {("ask", e) for e in unwired}]
    assert validate_graph(document, TOY) == []
    config = export_flow_config(document, TOY)
    assert ask_function(config, "check") == check
    Flow(config, handlers=TOY)


def test_a_graph_with_issues_is_refused_with_them():
    document = sample()
    document["flow"]["wires"].append({"source": "ask", "exit": "x", "target": "bye", "id": "w9"})
    with pytest.raises(GraphError) as raised:
        export_flow_config(document, TOY)
    assert raised.value.issues == validate_graph(document, TOY)
    assert "- flow/ask[x] (wire w9): unknown_exit: " in str(raised.value)


class Ticket(NodeData):
    ticket: str


@function
async def peek(flow_manager: Any, ticket: Ticket):
    """Peek at the node's ticket."""
    return {"ticket": ticket.ticket}


def test_what_flows_refuses_is_placed_on_the_graph_node_once():
    registry = NodeRegistry(
        node_types=[Ask, Look, MarkA, MarkB],
        functions=[lookup, peek],
        actions=[ring_bell],
        global_functions=[help_me],
        inputs=TOY.inputs,
    )
    document = sample()
    document["subflows"]["verify"]["nodes"][1]["settings"]["functions"].append({"name": "peek"})
    issues = validate_graph(document, registry)
    assert [(i.code, i.subflow, i.node_id) for i in issues] == [
        ("not_runnable", "verify", "check_id")
    ]
    assert "peek" in issues[0].message and "ticket: Field required" in issues[0].message


def nodes(flow: Flow) -> dict[str, Any]:
    """What each node of the sample's flow says, by the name Flows runs it under."""
    names = ["hello", "ask", "look", "bye", "verify_first.check_id", "verify_again.check_id"]
    return {name: flow.node(name)["task_messages"] for name in names}


def test_an_exported_config_runs_with_no_graph_after_it_is_written_out(tmp_path: Path):
    config = export_flow_config(sample(), TOY)
    as_yaml = yaml.safe_dump(dumped(config), sort_keys=False)
    as_json = json.dumps(dumped(config))
    (tmp_path / "flow.yaml").write_text(as_yaml)
    (tmp_path / "flow.json").write_text(as_json)
    for ejected in (
        FlowConfig.from_yaml(as_yaml),
        FlowConfig.from_json(as_json),
        FlowConfig.from_file(tmp_path / "flow.yaml"),
        FlowConfig.from_file(tmp_path / "flow.json"),
    ):
        assert dumped(ejected) == EXPECTED
        assert nodes(Flow(ejected, handlers=TOY)) == nodes(Flow(config, handlers=TOY))


def test_importing_flows_doesnt_import_graphs():
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, pipecat.flows; print('pipecat.flows.graph' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert loaded.stdout.strip() == "False"


def test_graphs_use_only_what_flows_makes_public():
    allowed = {*pipecat.flows.__all__, "FlowsDirectFunctionWrapper", "case_key", "RETURN"}
    used = {
        alias.name
        for path in Path(pipecat.flows.graph.__file__).parent.glob("*.py")
        for statement in ast.walk(ast.parse(path.read_text()))
        if isinstance(statement, ast.ImportFrom)
        and (statement.module or "").startswith("pipecat.flows")
        and not (statement.module or "").startswith("pipecat.flows.graph")
        for alias in statement.names
    }
    assert "FlowConfig" in used and used <= allowed
