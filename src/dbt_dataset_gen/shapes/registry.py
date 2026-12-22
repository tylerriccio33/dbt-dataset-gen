"""The shape of each role. To add one, write a module next to `lookup` and list it here."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from dbt_dataset_gen.inference.markers import TableRole
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes import bridges, copies, details, histories, lookup, periodic, totals
from dbt_dataset_gen.shapes.spine import NoShape, Spine


@dataclass(frozen=True)
class Shape:
    """How a role turns into rows.

    `rows` returns how many rows the table gets if the user asks for no number. `spine` returns
    the query for `scope.rows` rows, or why the table cannot have the shape. The planner may want
    more or fewer rows than `rows` said, since `rows_per_table` wins.
    """

    rows: Callable[[Scope], int]
    spine: Callable[[Scope], Spine | NoShape]


SHAPES: Mapping[TableRole, Shape] = {
    TableRole.AGGREGATE: Shape(totals.rows, totals.spine),
    TableRole.BRIDGE: Shape(bridges.rows, bridges.spine),
    TableRole.COPY: Shape(copies.rows, copies.spine),
    TableRole.HISTORY: Shape(histories.rows, histories.spine),
    TableRole.DETAIL: Shape(details.rows, details.spine),
    TableRole.LOOKUP: Shape(lookup.rows, lookup.spine),
    TableRole.PERIODIC: Shape(periodic.rows, periodic.spine),
}
