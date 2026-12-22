"""Ids with words in front, like `orig_txn_id`, hold the ids of the id that they end in."""

from collections.abc import Mapping

import pytest

from dbt_dataset_gen import GenerationReport
from dbt_dataset_gen.errors import RepeatingIdWarning
from tests.helpers import Data, Spec, Table, check, column, relationship, unique_set

INT = "integer"


def ids(*names: str, data_type: str = INT) -> list[Spec]:
    """Return integer columns of those names."""
    return [column(n, data_type) for n in names]


def lines(report: GenerationReport) -> list[str]:
    """Return the decisions as the report says them."""
    return [str(d) for d in report.decisions]


BANK: Mapping[str, list[Spec]] = {
    "acct": [*ids("acct_id", "parent_acct_id", "prev_acct_id"), column("acct_nm", "varchar")],
    "cust": ids("cust_id", "primary_cust_id", "joint_cust_id", "bill_to_cust_id"),
    "txn": ids(
        "txn_id", "acct_id", "orig_txn_id", "from_acct_id", "to_acct_id", "dr_acct_id",
        "cr_acct_id", "rel_acct_id", "src_acct_id", "tgt_acct_id",
    ),
    "emp": ids("emp_id", "mgr_emp_id", "opened_by_emp_id"),
    "addr": ids("addr_id"),
    "orders": ids("order_id", "ship_to_addr_id", "bill_to_cust_id"),
    "party": ids("party_id", "rltd_party_id", "beneficiary_party_id"),
}  # fmt: skip
# Each column, and the home of its values.
HOMES = [
    ("acct", "parent_acct_id", "acct", "acct_id"),
    ("acct", "prev_acct_id", "acct", "acct_id"),
    ("cust", "primary_cust_id", "cust", "cust_id"),
    ("cust", "joint_cust_id", "cust", "cust_id"),
    ("txn", "orig_txn_id", "txn", "txn_id"),
    ("txn", "from_acct_id", "acct", "acct_id"),
    ("txn", "to_acct_id", "acct", "acct_id"),
    ("txn", "dr_acct_id", "acct", "acct_id"),
    ("txn", "cr_acct_id", "acct", "acct_id"),
    ("txn", "rel_acct_id", "acct", "acct_id"),
    ("txn", "src_acct_id", "acct", "acct_id"),
    ("txn", "tgt_acct_id", "acct", "acct_id"),
    ("emp", "mgr_emp_id", "emp", "emp_id"),
    ("emp", "opened_by_emp_id", "emp", "emp_id"),
    ("orders", "ship_to_addr_id", "addr", "addr_id"),
    ("orders", "bill_to_cust_id", "cust", "cust_id"),
    ("party", "rltd_party_id", "party", "party_id"),
    ("party", "beneficiary_party_id", "party", "party_id"),
]
SELF = [(t, c, home) for t, c, h, home in HOMES if t == h]


def lost(data: Data, table: str, name: str, home: str, key: str) -> float:
    """Return how many values of a column are no values of its home."""
    return data.number(
        f"SELECT count(*) FROM raw.{table} AS c WHERE {name} IS NOT NULL AND NOT EXISTS "  # ruff: ignore[suspicious-sql-string-construction]
        f"(SELECT 1 FROM raw.{home} AS h WHERE h.{key} = c.{name})"
    )


def cycles(data: Data, table: str, name: str, key: str) -> float:
    """Return how many rows reach themselves by following `name` to `key`."""
    return data.number(
        f"WITH RECURSIVE up(start, node, depth) AS (SELECT {key}, {name}, 1 FROM raw.{table} "  # ruff: ignore[suspicious-sql-string-construction]
        f"UNION ALL SELECT up.start, t.{name}, up.depth + 1 FROM up JOIN raw.{table} AS t "
        f"ON t.{key} = up.node WHERE up.depth < 1000 AND up.node <> up.start) "
        "SELECT count(*) FROM up WHERE node = start"
    )


@pytest.fixture
def bank(data: Data) -> GenerationReport:
    """Return the report of the bank tables, 300 rows each."""
    return data.run(dict(BANK), rows=300, counts={"txn": 300, "orders": 300})


@pytest.mark.parametrize("case", HOMES)
def test_values_come_from_the_home(
    bank: GenerationReport, data: Data, case: tuple[str, str, str, str]
) -> None:
    """Every value of a prefixed id is an id of its home, and most rows have one."""
    table, name, home, key = case
    assert lost(data, table, name, home, key) == 0
    assert data.number(f"SELECT count({name}) FROM raw.{table}") > 0  # ruff: ignore[suspicious-sql-string-construction]
    assert any(line.startswith(f"s.{table}.{name}: ") for line in lines(bank))


@pytest.mark.parametrize(("table", "name", "key"), SELF)
def test_rows_point_to_earlier_rows(
    bank: GenerationReport, data: Data, table: str, name: str, key: str
) -> None:
    """A reference to its own table is mostly NULL, never the row itself, and never a cycle."""
    assert data.number(f"SELECT count(*) FROM raw.{table} WHERE {name} = {key}") == 0  # ruff: ignore[suspicious-sql-string-construction]
    share = data.number(f"SELECT avg(CAST({name} IS NULL AS INTEGER)) FROM raw.{table}")  # ruff: ignore[suspicious-sql-string-construction]
    assert 0.6 < share < 0.95
    assert cycles(data, table, name, key) == 0
    assert f"s.{table}.{name}: points to an earlier row" in "\n".join(lines(bank))


def test_pairs_differ(bank: GenerationReport, data: Data) -> None:
    """Money moves from one account to another one."""
    del bank
    for first, second in (("from", "to"), ("dr", "cr"), ("src", "tgt")):
        same = f"SELECT count(*) FROM raw.txn WHERE {first}_acct_id = {second}_acct_id"  # ruff: ignore[suspicious-sql-string-construction]
        assert data.number(same) == 0


def test_decision_text(bank: GenerationReport) -> None:
    """The report says where the values come from and what the words in front mean."""
    found = lines(bank)
    assert (
        "s.txn.orig_txn_id: points to an earlier row (its name ends in txn_id; "
        "original marks the original one)"
    ) in found
    assert (
        "s.orders.ship_to_addr_id: takes values from s.addr.addr_id "
        "(its name ends in addr_id; ship marks what it serves)"
    ) in found


def test_unknown_words_still_refer(data: Data) -> None:
    """Any words in front give the home of the id it ends in, and the report says it guesses."""
    report = data.run({"acct": ids("acct_id"), "txn": ids("txn_id", "gl_acct_id", "orig_foo_id")})
    assert lost(data, "txn", "gl_acct_id", "acct", "acct_id") == 0
    assert any("gl is no known word for a part, which is a guess" in line for line in lines(report))
    assert not any(line.startswith("s.txn.orig_foo_id: takes") for line in lines(report))


def test_abbreviations_pair_ids(data: Data) -> None:
    """`account_id` of `accounts` and `acct_id` of `txn` are the same id."""
    report = data.run({"accounts": ids("account_id"), "txn": ids("txn_id", "acct_id")})
    same = "SELECT count(*) FROM raw.txn WHERE acct_id NOT IN (SELECT account_id FROM raw.accounts)"
    assert data.number(same) == 0
    assert "s.txn.acct_id: takes values from s.accounts.account_id" in "\n".join(lines(report))


@pytest.mark.parametrize(
    ("table", "own", "pointer"),
    [
        ("TXN", "TXN_ID", "ORIG_TXN_ID"),
        ("Txn", "TxnId", "OrigTxnId"),
        ("category", "id", "parent_id"),
    ],
)
def test_any_style(data: Data, table: str, own: str, pointer: str) -> None:
    """Case and style do not matter, and `parent_id` points to the bare id of its table."""
    _ = data.run({table: ids(own, pointer)}, counts={table: 200})
    where = f'raw."{table}"'
    assert data.number(f'SELECT count(*) FROM {where} WHERE "{pointer}" = "{own}"') == 0  # ruff: ignore[suspicious-sql-string-construction]
    orphans = (
        f'SELECT count(*) FROM {where} AS c WHERE "{pointer}" IS NOT NULL AND "{pointer}" NOT IN '  # ruff: ignore[suspicious-sql-string-construction]
        f'(SELECT "{own}" FROM {where})'
    )
    assert data.number(orphans) == 0
    assert 0 < data.number(f'SELECT count("{pointer}") FROM {where}') < 100  # ruff: ignore[suspicious-sql-string-construction]


@pytest.mark.parametrize(
    ("spec", "why"),
    [
        (column("orig_txn_id", INT, tests=("not_null",)), "it is never NULL"),
        (column("orig_txn_id", INT, tests=(relationship("acct", "acct_id"),)), "its tests choose"),
        (column("orig_txn_id", INT, tests=("unique",)), "its tests make it a key"),
        (column("orig_txn_id", INT, meta={"min": 1, "max": 9}), "its meta chooses its values"),
        (column("orig_txn_id", INT, constraints=(check("orig_txn_id IS NOT NULL"),)), "a check"),
        (column("orig_txn_id", "date"), "DATE may not hold every id of s.txn.txn_id"),
    ],
)
def test_metadata_wins(data: Data, spec: Spec, why: str) -> None:
    """Tests, constraints, meta and types keep the usual values, and the report says why."""
    tables = {"acct": ids("acct_id"), "txn": [*ids("txn_id", "acct_id"), spec]}
    report = data.run(tables)
    found = [line for line in lines(report) if line.startswith("s.txn.orig_txn_id: does not refer")]
    assert len(found) == 1
    assert why in found[0]


def test_composite_key_wins(data: Data) -> None:
    """A member of a unique set keeps its usual values."""
    tables = {"txn": ids("txn_id", "orig_txn_id")}
    report = data.run(tables, constraints={"txn": [unique_set("txn_id", "orig_txn_id")]})
    assert any("orig_txn_id: does not refer" in line for line in lines(report))


def test_demanded_wins(data: Data) -> None:
    """A column that a picky child needs keeps its usual values."""
    child = column("x", INT, tests=("unique", relationship("txn", "orig_txn_id")))
    report = data.run({"txn": ids("txn_id", "orig_txn_id"), "kid": [child]}, counts={"kid": 10})
    assert any("another table needs its values" in line for line in lines(report))


def test_target_that_repeats(data: Data) -> None:
    """Rows point to earlier ones only by an id that is distinct and never NULL."""
    own = column("txn_id", INT, constraints=(check("txn_id > -5"),))
    with pytest.warns(RepeatingIdWarning, match="not unique"):
        report = data.run({"txn": [own, column("orig_txn_id", INT)]})
    found = [line for line in lines(report) if line.startswith("s.txn.orig_txn_id: does not")]
    assert found == [
        "s.txn.orig_txn_id: does not refer to s.txn.txn_id (txn_id may repeat or be NULL)"
    ]


def test_a_cycle_drops_the_reference(data: Data) -> None:
    """A home that only comes later gives no values, and the report says why."""
    tables = {"acct": ids("acct_id", "primary_txn_id"), "txn": ids("txn_id", "acct_id")}
    report = data.run(tables)
    assert data.overlap("txn", "acct", "acct_id") == 1
    assert any(
        line.startswith("s.acct.primary_txn_id: does not take values from s.txn.txn_id")
        and "would form a cycle" in line
        for line in lines(report)
    )


@pytest.mark.parametrize(("rows", "null_rate"), [(0, 0.1), (1, 0.1), (2, 0.0), (50, 0.0)])
def test_small_tables_and_no_nulls(data: Data, rows: int, null_rate: float) -> None:
    """The first row has nothing before it, and without NULLs every other row points back."""
    _ = data.run({"acct": ids("acct_id", "parent_acct_id")}, rows=rows, null_rate=null_rate)
    assert data.number("SELECT count(*) FROM raw.acct") == rows
    pointing = data.number("SELECT count(parent_acct_id) FROM raw.acct")
    if null_rate == 0 or rows < 2:
        assert pointing == max(rows - 1, 0)
    assert cycles(data, "acct", "parent_acct_id", "acct_id") == 0


def test_meta_null_rate(data: Data) -> None:
    """The meta decides how often a pointer is NULL."""
    pointer = column("parent_acct_id", INT, meta={"null_rate": 0.0})
    _ = data.run({"acct": [column("acct_id", INT), pointer]}, rows=40)
    assert data.number("SELECT count(parent_acct_id) FROM raw.acct") == 39


def test_short_text_pointer(data: Data) -> None:
    """A pointer of short text holds only the ids that fit."""
    pointer = column("orig_txn_id", "varchar(2)")
    _ = data.run({"txn": [column("txn_id", INT), pointer]}, rows=300, null_rate=0.0)
    assert data.number("SELECT max(length(orig_txn_id)) FROM raw.txn") <= 2
    assert data.number("SELECT count(orig_txn_id) FROM raw.txn") > 0


def test_lone_home(data: Data) -> None:
    """With one account, money cannot move between two, and nothing breaks."""
    tables = {"acct": ids("acct_id"), "txn": ids("txn_id", "from_acct_id", "to_acct_id")}
    _ = data.run(tables, counts={"acct": 1, "txn": 100}, null_rate=0.0)
    assert data.number("SELECT count(*) FROM raw.txn WHERE from_acct_id = to_acct_id") == 100


def test_copy_of_a_table_with_a_pointer(data: Data) -> None:
    """A copy takes the pointer of its base row by row."""
    columns = [*ids("acct_id", "parent_acct_id"), column("acct_nm", "varchar")]
    _ = data.run({"acct": columns, "acct_bkp": columns})
    same = (
        "SELECT count(*) FROM raw.acct a JOIN raw.acct_bkp b USING (acct_id) "
        "WHERE a.parent_acct_id IS NOT DISTINCT FROM b.parent_acct_id"
    )
    assert data.number(same) == 100


def test_meta_role_keeps_references(data: Data) -> None:
    """A table whose roles are off still refers by its names."""
    table = Table(ids("acct_id", "parent_acct_id"), {"role": "none"})
    _ = data.run({"acct": table})
    assert data.number("SELECT count(*) FROM raw.acct WHERE parent_acct_id = acct_id") == 0
