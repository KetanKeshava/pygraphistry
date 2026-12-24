"""Seeded one-hop and two-hop routes on Polars LazyFrames never hand out raw temporal-constructor text."""
import pytest

import graphistry
from graphistry.compute.gfql.index import index_trace
from graphistry.tests.compute.gfql.routes.switch import routes_off

pl = pytest.importorskip("polars")

TEMPORAL = "date({year: 2020, month: 1, day: 2})"
ONE_HOP = "MATCH (a {id: 0})-[r {rel: 'F'}]->(b) RETURN b.s AS s"
TWO_HOP = "MATCH (a {id: 0})-[r {rel: 'F'}]->(b)-[q {rel: 'F'}]->(c) RETURN DISTINCT c.s AS s"
SHAPES = {"one_hop": (ONE_HOP, "seeded_typed_hop"), "two_hop": (TWO_HOP, "seeded_lazy_two_hop")}


def _graph(values):
    nodes = pl.DataFrame({"id": [0, 1, 2, 3], "s": values}).lazy()
    edges = pl.DataFrame({"src": [0, 1], "dst": [1, 2], "rel": ["F", "F"]}).lazy()
    return graphistry.nodes(nodes, "id").edges(edges, "src", "dst")


def _answer(g, query):
    """The rows, or the class of the error the query raises."""
    try:
        out = g.gfql(query, engine="polars")._nodes
    except Exception as exc:  # the class is what the routes must agree on
        return type(exc)
    return (out.collect() if isinstance(out, pl.LazyFrame) else out).rows()


def _served(g, query):
    with index_trace() as trace:
        _answer(g, query)
    return [step.get("seam") for step in map(dict, trace) if step.get("served")]


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_returned_temporal_constructor_text_answers_like_the_general_path(shape):
    query, seam = SHAPES[shape]
    g = _graph(["x", TEMPORAL, TEMPORAL, "y"])
    with routes_off(["cypher-fast"]):
        general = _answer(g, query)
    assert general is NotImplementedError
    assert _answer(g, query) is general
    assert seam not in _served(g, query)


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_plain_text_is_still_served_by_the_route(shape):
    query, seam = SHAPES[shape]
    g = _graph(["x", "y (1)", "z", "w"])  # a "(" alone is not constructor text
    assert seam in _served(g, query)
    with routes_off(["cypher-fast"]):
        general = _answer(g, query)
    assert _answer(g, query) == general


@pytest.mark.route_engaged("cypher-fast")
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_constructor_text_on_rows_the_query_does_not_return_is_not_read(shape):
    query, seam = SHAPES[shape]
    g = _graph([TEMPORAL, "y", "z", TEMPORAL])  # the seed and an unreached node hold it; neither is returned
    assert seam in _served(g, query)
    with routes_off(["cypher-fast"]):
        general = _answer(g, query)
    assert _answer(g, query) == general
