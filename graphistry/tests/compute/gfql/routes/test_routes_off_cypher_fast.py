"""routes_off(["cypher-fast"]) switches off every Cypher fast route, including those the dispatcher imports at call time."""
import ast
import importlib
import inspect

import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace
from graphistry.tests.compute.gfql.routes.switch import _targets, routes_off

pl = pytest.importorskip("polars")

TWO_HOP = "MATCH (a {id: 0})-[r {rel: 'F'}]->(b)-[q {rel: 'F'}]->(c) RETURN DISTINCT c.id AS i"
CONVERGING = "MATCH (a)-[e1 {rel: 'F'}]->(x)<-[e2 {rel: 'F'}]-(b) WHERE a.id IN [0] AND b.id IN [2] RETURN DISTINCT x.id AS i"
SHAPES = {"two_hop": (TWO_HOP, "seeded_lazy_two_hop"), "converging": (CONVERGING, "seeded_lazy_converging")}


def _graph():
    nodes = pl.DataFrame({"id": [0, 1, 2]}).lazy()
    edges = pl.DataFrame({"s": [0, 1, 2], "d": [1, 2, 1], "rel": ["F", "F", "F"]}).lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "s", "d")


def _served(query):
    with index_trace() as trace:
        _graph().gfql(query, engine="polars")
    return [step.get("seam") for step in map(dict, trace) if step.get("served")]


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_lazy_route_serves_without_the_switch(shape, monkeypatch):
    monkeypatch.delenv("GFQL_ROUTES_OFF", raising=False)
    query, seam = SHAPES[shape]
    assert seam in _served(query)


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_routes_off_cypher_fast_switches_the_lazy_route_off(shape, monkeypatch):
    monkeypatch.delenv("GFQL_ROUTES_OFF", raising=False)
    query, seam = SHAPES[shape]
    with routes_off(["cypher-fast"]):
        assert seam not in _served(query)


def _dispatcher_call_time_routes():
    """(module, name) of every ``try_execute_*`` that gfql_unified imports inside a function."""
    import graphistry.compute.gfql_unified as unified

    tree = ast.parse(inspect.getsource(unified))
    found = set()
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(func):
            if isinstance(node, ast.ImportFrom) and node.module:
                found.update(
                    (node.module, alias.name) for alias in node.names if alias.name.startswith("try_execute_")
                )
    return found


def test_every_route_the_dispatcher_imports_at_call_time_is_switched_off():
    routes = _dispatcher_call_time_routes()
    assert routes, "the scan found no call-time route imports; update it if the dispatcher moved them"
    targets = {(getattr(mod, "__name__", None), name) for mod, name in _targets(["cypher-fast"])}
    missing = {(module, name) for module, name in routes if (importlib.import_module(module).__name__, name) not in targets}
    assert not missing
