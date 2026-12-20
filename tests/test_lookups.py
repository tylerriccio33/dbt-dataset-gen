"""Tables with one row per code, and columns that describe a code in any table."""

from collections.abc import Mapping
from itertools import starmap

import pytest

from dbt_dataset_gen import ImpossibleConstraintError
from tests.helpers import Data, Spec, Table, Test, check, column, relationship, unique_set

CODE_DESC = [column("acct_typ_cd", "varchar(10)"), column("acct_typ_desc", "varchar(60)")]


def accepts(*values: object) -> Test:
    """Return an accepted_values test."""
    return ("accepted_values", {"values": list(values)})


def values(data: Data, table: str, name: str) -> list[str]:
    """Return the values of a column as sorted text, with NULL as an empty string."""
    rows = data.conn.execute(
        f"SELECT coalesce(CAST({name} AS VARCHAR), '') AS v FROM raw.{table} ORDER BY v"  # ruff: ignore[suspicious-sql-string-construction]
    ).fetchall()
    found: list[object] = [row[0] for row in rows]
    return [str(v) for v in found]


def orphans(data: Data, child: tuple[str, str], lookup: tuple[str, str]) -> float:
    """Return how many rows a join to the lookup loses or repeats."""
    (table, name), (parent, key) = child, lookup
    joined = data.number(
        f"SELECT count(*) FROM raw.{table} AS c JOIN raw.{parent} AS p "  # ruff: ignore[suspicious-sql-string-construction]
        f"ON CAST(c.{name} AS VARCHAR) = CAST(p.{key} AS VARCHAR)"
    )
    return joined - data.number(f"SELECT count({name}) FROM raw.{table}")  # ruff: ignore[suspicious-sql-string-construction]


def is_function(data: Data, table: str, code: str, label: str) -> bool:
    """Return whether each code has one description, and no description goes without a code."""
    wrong = data.number(
        f"SELECT count(*) FROM (SELECT {code} FROM raw.{table} GROUP BY {code} "  # ruff: ignore[suspicious-sql-string-construction]
        f"HAVING count(DISTINCT {label}) > 1 OR count({label}) NOT IN (0, count(*)) "
        f"OR ({code} IS NULL) <> (count({label}) = 0))"
    )
    return wrong == 0


@pytest.mark.parametrize(
    "names",
    [
        ("acct_typ_lkp", "acct_typ_cd", "acct_typ_desc", "acct_typ_cd"),
        ("LKP_ACCT_TYP", "ACCT_TYP_CODE", "ACCT_TYP_NM", "accountTypeCd"),
        ("ref_account_types", "cd", "desc", "acct_typ_cd"),
        ("ref_acct_typ", "acct_typ", "description", "acct_typ_cd"),
        ("acct_typ_lkp", "acct_typ_cd", "acct_typ_desc", "acct_typ"),
        ("acct_typ_lkp", "typ_cd", "typ_desc", "acct_typ_cd"),
        ("acct_typ_cd", "acct_typ_cd", "acct_typ_txt", "acct_typ_cd"),
        ("product_type", "product_type_id", "product_type_nm", "prod_typ_id"),
        ("product_type", "id", "name", "product_type_id"),
        ("dim_product_type", "product_type_key", "product_type_desc", "product_type_key"),
        ("lkp_mcc", "mcc", "mcc_desc", "mcc"),
        ("country", "country_cd", "country_nm", "country_code"),
    ],
)
@pytest.mark.parametrize("data_type", ["varchar", "varchar(3)", "char(4)", "integer"])
def test_codes_join_to_their_lookup(
    data: Data, names: tuple[str, str, str, str], data_type: str
) -> None:
    """A join to the lookup neither loses nor repeats rows, and both describe a code alike."""
    lookup, key, label, user = names
    tables = {
        "acct": [
            column("acct_id", "integer"),
            column(user, data_type),
            column(f"{user}_desc" if user == "mcc" else f"{user.rpartition('_')[0]}_desc", "text"),
        ],
        lookup: [column(key, data_type), column(label, "varchar(60)")],
    }
    report = data.run(tables, rows=200)
    assert 2 <= report.tables[f"s.{lookup}"] <= 8
    assert data.has_unique_ids(lookup, key, report.tables[f"s.{lookup}"])
    assert data.number(f'SELECT count(*) - count("{label}") FROM raw.{lookup}') == 0  # ruff: ignore[suspicious-sql-string-construction]
    assert orphans(data, ("acct", user), (lookup, key)) == 0
    assert data.distinct("acct", user) >= 2
    assert report.generators[f"s.{lookup}.{key}"] == "lookup"


def test_descriptions_agree_and_read_well(data: Data) -> None:
    """The real codes come with their descriptions, in the lookup and in other tables."""
    _ = data.run({"acct_typ_lkp": CODE_DESC, "acct": CODE_DESC, "txn": [CODE_DESC[1]]})
    assert "CHK" in values(data, "acct_typ_lkp", "acct_typ_cd")
    assert "Checking" in values(data, "acct_typ_lkp", "acct_typ_desc")
    assert is_function(data, "acct", "acct_typ_cd", "acct_typ_desc")
    wrong = (
        "SELECT count(*) FROM raw.acct AS a JOIN raw.acct_typ_lkp AS l USING (acct_typ_cd) "
        "WHERE a.acct_typ_desc <> l.acct_typ_desc"
    )
    assert data.number(wrong) == 0
    assert data.overlap("txn", "acct_typ_lkp", "acct_typ_desc") == 1


def test_parent_code_and_other_keys(data: Data) -> None:
    """A lookup can have an id, a code and a category, each with its own description."""
    report = data.run(
        {
            "txn_typ_lkp": [
                column("txn_typ_id", "integer"),
                column("txn_typ_cd", "varchar(5)"),
                column("txn_typ_desc", "varchar"),
                column("txn_ctgy_cd", "varchar(5)"),
                column("txn_ctgy_desc", "varchar"),
                column("actv_ind", "char(1)"),
            ],
            "txn_ctgy_lkp": [column("txn_ctgy_cd", "varchar(5)"), column("txn_ctgy_nm", "text")],
        }
    )
    rows = report.tables["s.txn_typ_lkp"]
    assert rows == 8
    for name in ("txn_typ_id", "txn_typ_cd", "txn_typ_desc"):
        assert data.has_unique_ids("txn_typ_lkp", name, rows)
    assert is_function(data, "txn_typ_lkp", "txn_ctgy_cd", "txn_ctgy_desc")
    assert orphans(data, ("txn_typ_lkp", "txn_ctgy_cd"), ("txn_ctgy_lkp", "txn_ctgy_cd")) == 0
    assert "Payments" in values(data, "txn_ctgy_lkp", "txn_ctgy_nm")


@pytest.mark.parametrize(
    ("code_type", "code", "kind"),
    [
        ("varchar(20)", "varchar(20)", "ACCT_TYP"),
        ("varchar(3)", "varchar(20)", "2"),
        ("integer", "varchar(20)", "2"),
    ],
)
def test_lookup_of_many_lists(data: Data, code_type: str, code: str, kind: str) -> None:
    """A table with a code type holds all the codes that have no lookup of their own."""
    tables = {
        "ref_code": [
            column("code_type", code_type),
            column("code", code),
            column("code_desc", "varchar(40)"),
        ],
        "acct": [column("chnl_cd", "varchar"), *CODE_DESC, column("ccy_cd", "char(3)")],
        "ccy_lkp": [column("ccy_cd", "char(3)"), column("ccy_nm", "varchar")],
    }
    report = data.run(tables, constraints={"ref_code": [unique_set("code_type", "code")]})
    assert report.tables["s.ref_code"] == 15
    assert data.distinct("ref_code", "code_type") == 2
    lost = (
        "SELECT count(*) FROM raw.acct AS a LEFT JOIN raw.ref_code AS r ON r.code = a.acct_typ_cd "  # ruff: ignore[suspicious-sql-string-construction]
        f"AND CAST(r.code_type AS VARCHAR) = '{kind}' AND r.code_desc = a.acct_typ_desc "
        "WHERE a.acct_typ_cd IS NOT NULL AND r.code IS NULL"
    )
    assert data.number(lost) == 0


def test_many_lists_with_metadata(data: Data) -> None:
    """Accepted lists decide which lists there are, and impossible wishes leave usual values."""
    columns = [
        column("code_type", "varchar", tests=(accepts("ACCT_TYP", "colour"),)),
        column("code", "varchar"),
        column("code_desc", "varchar"),
    ]
    report = data.run({"code_lkp": columns})
    assert report.tables == {"s.code_lkp": 16}
    assert "Checking" in values(data, "code_lkp", "code_desc")
    assert "Colour 3" in values(data, "code_lkp", "code_desc")
    report = data.run({"code_lkp": columns}, counts={"code_lkp": 50})
    assert report.tables == {"s.code_lkp": 50}
    assert any("16 codes for 50 rows" in str(d) for d in report.decisions)
    report = data.run({"code_lkp": columns}, counts={"code_lkp": 3})
    assert report.tables == {"s.code_lkp": 3}
    _ = data.run({"code_lkp": [column("code_type", "varchar"), column("code", "date")]})
    _ = data.run({"code_lkp": [column("code_type", "varchar"), column("code", "varchar")]})
    assert data.distinct("code_lkp", "code_type") == 4


ACCEPTED = accepts("gold", "silver_plus", "X1")


@pytest.mark.parametrize("side", ["lookup", "fact", "both", "child"])
def test_accepted_codes(data: Data, side: str) -> None:
    """The lookup holds exactly the accepted codes, whichever table accepts them."""
    tier = column("tier_typ_cd", "varchar", tests=(ACCEPTED,) if side in {"fact", "both"} else ())
    tests = (ACCEPTED, "unique") if side in {"lookup", "both"} else ()
    tables = {
        "cust": [tier, column("tier_typ_desc", "varchar")],
        "card": [column("tier_typ_cd", "varchar")],
        "tier_typ_lkp": [
            column("tier_typ_cd", "varchar", tests=tests),
            column("tier_typ_desc", "varchar"),
        ],
        "other": [
            column(
                "tier",
                "varchar",
                tests=(
                    relationship("tier_typ_lkp", "tier_typ_cd"),
                    *((ACCEPTED,) if side == "child" else ()),
                ),
            )
        ],
    }
    report = data.run(tables)
    assert report.tables["s.tier_typ_lkp"] == 3
    assert values(data, "tier_typ_lkp", "tier_typ_cd") == ["X1", "gold", "silver_plus"]
    assert values(data, "tier_typ_lkp", "tier_typ_desc") == ["Gold", "Silver Plus", "Tier Type X1"]
    for table in ("cust", "card"):
        assert orphans(data, (table, "tier_typ_cd"), ("tier_typ_lkp", "tier_typ_cd")) == 0
    assert is_function(data, "cust", "tier_typ_cd", "tier_typ_desc")


def test_accepted_codes_in_fixed_length(data: Data) -> None:
    """Accepted codes keep their length in a CHAR column, so that they still join."""
    tables = {
        "x_typ_lkp": [column("x_typ_cd", "char(4)"), column("x_typ_desc", "varchar")],
        "t": [column("x_typ_cd", "char(4)", tests=(accepts("A", "B "),))],
        "u": [column("x_typ_cd", "char(4)")],
        "y_lkp": [column("y_cd", "char(4)", tests=(accepts("A", "B"),))],
    }
    _ = data.run(tables)
    assert values(data, "x_typ_lkp", "x_typ_cd") == ["A", "B "]
    assert values(data, "y_lkp", "y_cd") == ["A", "B"]
    for table in ("t", "u"):
        assert orphans(data, (table, "x_typ_cd"), ("x_typ_lkp", "x_typ_cd")) == 0


def test_accepted_codes_that_collide(data: Data) -> None:
    """Values that the type makes equal count once, and numbers stay in their range."""
    report = data.run(
        {
            "a_typ_lkp": [column("a_typ_cd", "integer", tests=(accepts(1, "1", "01", 300),))],
            "b_typ_lkp": [column("b_typ_cd", "varchar(2)")],
            "t": [
                column("b_typ_cd", "varchar", tests=(accepts("A", "long", True, 1.5, "B"),)),
                column("c_typ_cd", "decimal(3,1)", tests=(accepts(7, "1.5"),)),
            ],
            "c_typ_lkp": [column("c_typ_cd", "decimal(3,1)"), column("c_typ_desc", "varchar")],
        }
    )
    assert report.tables["s.a_typ_lkp"] == 2
    assert values(data, "a_typ_lkp", "a_typ_cd") == ["1", "300"]
    assert values(data, "b_typ_lkp", "b_typ_cd") == ["A", "B"]
    assert values(data, "c_typ_lkp", "c_typ_desc") == ["C Type 7"]


@pytest.mark.parametrize(
    ("data_type", "rows", "key"),
    [
        ("varchar", 30, "lookup"),
        ("varchar(4)", 30, "lookup"),
        ("varchar(2)", 30, "lookup"),
        ("varchar(1)", 30, "lookup"),
        ("char(6)", 300, "lookup"),
        ("integer", 30, "lookup"),
        ("uuid", 30, "lookup"),
        ("varchar(1)", 40, "codes"),
        ("tinyint", 200, "lookup"),
        ("tinyint", 300, "codes"),
    ],
)
def test_more_rows_than_codes(data: Data, data_type: str, rows: int, key: str) -> None:
    """The user can ask for more codes, as far as the type goes."""
    columns = [column("acct_typ_cd", data_type), column("acct_typ_desc", "varchar")]
    report = data.run({"acct_typ_lkp": columns, "t": columns}, counts={"acct_typ_lkp": rows})
    assert report.tables["s.acct_typ_lkp"] == rows
    assert report.generators["s.acct_typ_lkp.acct_typ_cd"] == key
    if key == "lookup":
        assert data.has_unique_ids("acct_typ_lkp", "acct_typ_cd", rows)
        assert orphans(data, ("t", "acct_typ_cd"), ("acct_typ_lkp", "acct_typ_cd")) == 0
    assert is_function(data, "t", "acct_typ_cd", "acct_typ_desc")


def test_more_rows_than_accepted_codes(data: Data) -> None:
    """Made up codes avoid those that another table accepts, or give way to a declared list."""
    odd = accepts("TYP9", "X10", "TYP11")
    report = data.run(
        {
            "z_typ_lkp": [column("z_typ_cd", "varchar(6)"), column("z_typ_desc", "varchar")],
            "t": [column("z_typ_cd", "varchar", tests=(odd,))],
            "y_typ_lkp": [column("y_typ_cd", "varchar(1)")],
            "u": [column("y_typ_cd", "varchar", tests=(accepts("A", "B"),))],
            "w_typ_lkp": [column("w_typ_cd", "varchar", tests=(accepts("A", "B"),))],
        },
        counts={"z_typ_lkp": 20, "y_typ_lkp": 20, "w_typ_lkp": 20},
    )
    assert data.has_unique_ids("z_typ_lkp", "z_typ_cd", 20)
    assert data.distinct("w_typ_lkp", "w_typ_cd") == 2
    assert report.tables["s.y_typ_lkp"] == 20
    rejected = [str(d) for d in report.decisions if d.rejected]
    for name in ("w_typ", "y_typ"):
        line = (
            f"s.{name}_lkp: rows do not have the shape of a lookup "
            f"({name}_cd does not hold 20 different codes)"
        )
        assert line in rejected


def test_fewer_rows_than_codes(data: Data) -> None:
    """Other tables use only the remaining codes, and an empty lookup stops nobody."""
    tables = {"acct_typ_lkp": CODE_DESC, "acct": CODE_DESC}
    for rows in (3, 1, 0):
        report = data.run(tables, counts={"acct_typ_lkp": rows})
        assert report.tables == {"s.acct_typ_lkp": rows, "s.acct": 100}
        assert is_function(data, "acct", "acct_typ_cd", "acct_typ_desc")
        if rows > 0:
            assert orphans(data, ("acct", "acct_typ_cd"), ("acct_typ_lkp", "acct_typ_cd")) == 0
    report = data.run(tables, rows=0)
    assert report.tables == {"s.acct_typ_lkp": 0, "s.acct": 0}
    report = data.run(tables, rows=1)
    assert report.tables == {"s.acct_typ_lkp": 8, "s.acct": 1}


@pytest.mark.parametrize("unique", [True, False])
def test_lookup_that_references_a_table(data: Data, *, unique: bool) -> None:
    """A lookup with a relationship holds each code of its parent once."""
    tests: tuple[Test, ...] = (
        relationship("acct", "acct_typ_cd"),
        *(("unique",) if unique else ()),
    )
    report = data.run(
        {
            "acct_typ_lkp": [
                column("acct_typ_cd", "varchar", tests=tests),
                column("acct_typ_desc", "varchar"),
                column("acct_typ_id", "integer"),
            ],
            "acct": CODE_DESC,
            "txn": CODE_DESC,
        }
    )
    rows = report.tables["s.acct_typ_lkp"]
    assert 2 <= rows <= 8
    assert report.warnings == ()
    assert data.has_unique_ids("acct_typ_lkp", "acct_typ_cd", rows)
    assert data.has_unique_ids("acct_typ_lkp", "acct_typ_id", rows)
    assert is_function(data, "acct_typ_lkp", "acct_typ_cd", "acct_typ_desc")
    for table in ("acct", "txn"):
        assert orphans(data, (table, "acct_typ_cd"), ("acct_typ_lkp", "acct_typ_cd")) == 0
        wrong = (
            f"SELECT count(*) FROM raw.{table} AS a JOIN raw.acct_typ_lkp AS l "  # ruff: ignore[suspicious-sql-string-construction]
            "USING (acct_typ_cd) WHERE a.acct_typ_desc <> l.acct_typ_desc"
        )
        assert data.number(wrong) == 0


def test_lookup_that_references_a_table_in_vain(data: Data) -> None:
    """With a number of rows or accepted values of its own, the key is an ordinary column."""
    accepted = accepts("A", "B")
    rel = relationship("acct", "acct_typ_cd")
    report = data.run(
        {
            "acct_typ_lkp": [column("acct_typ_cd", "varchar", tests=(rel,))],
            "sts_lkp": [
                column("sts_cd", "varchar", tests=(relationship("acct", "sts_cd"), accepted))
            ],
            "acct": [
                column("acct_typ_cd", "varchar"),
                column("sts_cd", "varchar", tests=(accepts("A", "B", "C"),)),
            ],
        },
        counts={"acct_typ_lkp": 40},
    )
    assert report.tables["s.acct_typ_lkp"] == 40
    assert data.overlap("acct_typ_lkp", "acct", "acct_typ_cd") == 1
    assert set(values(data, "sts_lkp", "sts_cd")) <= {"A", "B"}


def test_children_that_need_many_codes(data: Data) -> None:
    """A lookup grows if a unique column depends on it, directly or through another table."""
    rel = relationship("acct_typ_lkp", "acct_typ_cd")
    report = data.run(
        {
            "acct_typ_lkp": [*CODE_DESC, column("note", "varchar")],
            "limits": [column("typ", "varchar", tests=("unique", rel))],
            "ref_x": [column("x_cd", "varchar"), column("x_desc", "varchar")],
            "mid": [column("x", "varchar", tests=(relationship("ref_x", "x_cd"),))],
            "leaf": [column("x", "varchar", tests=("unique", relationship("mid", "x")))],
            "sts_lkp": [column("sts_cd", "varchar"), column("owner", "varchar")],
            "notes": [column("by", "varchar", tests=(relationship("sts_lkp", "owner"),))],
        },
        counts={"limits": 40, "leaf": 20, "mid": 400},
        null_rate=0.0,
    )
    assert report.tables["s.acct_typ_lkp"] == 40
    assert data.distinct("limits", "typ") == 40
    assert report.tables["s.ref_x"] == 20
    assert report.tables["s.sts_lkp"] == 100
    assert any(
        str(d) == "s.acct_typ_lkp: 40 rows (another table needs that many)"
        for d in report.decisions
    )


@pytest.mark.parametrize(("data_type", "rows"), [("varchar", 100), ("varchar(1)", 8)])
def test_unique_codes_in_other_tables(data: Data, data_type: str, rows: int) -> None:
    """A lookup grows for a unique code elsewhere, unless its type has no room."""
    tables = {
        "limits": [column("fee_typ_cd", "varchar", tests=("unique", "not_null"))],
        "fee_typ_lkp": [column("fee_typ_cd", data_type), column("fee_typ_desc", "varchar")],
    }
    report = data.run(tables)
    assert report.tables["s.fee_typ_lkp"] == rows
    assert data.has_unique_ids("fee_typ_lkp", "fee_typ_cd", rows)
    assert data.has_unique_ids("limits", "fee_typ_cd", 100)
    assert data.overlap("limits", "fee_typ_lkp", "fee_typ_cd") == rows / 100


def test_metadata_on_the_code(data: Data) -> None:
    """A check, an override or a declared key on the code beats the shape."""
    specs: dict[str, list[Spec]] = {
        "a_typ_lkp": [column("a_typ_cd", "varchar", constraints=(check("a_typ_cd <> 'TYP1'"),))],
        "b_typ_lkp": [column("b_typ_cd", "varchar", meta={"fakeit": "animal_pet_name"})],
        "c_typ_lkp": [column("c_typ_cd", "varchar", constraints=({"type": "primary_key"},))],
    }
    report = data.run(specs)
    reasons = {d.table: d.evidence for d in report.decisions if "shape" in d.conclusion}
    assert reasons == {
        "s.a_typ_lkp": ("a_typ_cd: a check constraint limits its values",),
        "s.b_typ_lkp": ("b_typ_cd: its meta chooses its values",),
    }
    assert data.has_unique_ids("c_typ_lkp", "c_typ_cd", 8)


def described(
    *tests: Test,
    constraints: tuple[Mapping[str, object], ...] = (),
    meta: Mapping[str, object] | None = None,
) -> Spec:
    """Return a description with metadata of its own."""
    return column("fee_typ_desc", "varchar", tests=tests, constraints=constraints, meta=meta)


@pytest.mark.parametrize(
    ("label", "reason"),
    [
        (described("unique"), "a key decides its values"),
        (described(accepts("p", "q")), "accepted_values decide its values"),
        (described(relationship("words", "word")), "a relationship decides its values"),
        (
            described(constraints=(check("length(fee_typ_desc) < 4"),)),
            "a check constraint limits its values",
        ),
        (described(meta={"fakeit": "animal_pet_name"}), "its meta chooses its values"),
        (described(meta={"null_rate": 0.5}), "its meta chooses its values"),
    ],
)
def test_metadata_on_the_description(data: Data, label: Spec, reason: str) -> None:
    """A description with rules of its own is an ordinary column."""
    report = data.run(
        {
            "words": [column("word", "varchar", tests=("not_null",))],
            "t": [column("fee_typ_cd", "varchar"), label],
        }
    )
    line = f"s.t.fee_typ_desc: does not describe fee_typ_cd ({reason})"
    assert line in [str(d) for d in report.decisions if d.rejected]


def test_description_that_others_need(data: Data) -> None:
    """A unique child needs many descriptions, so they stay ordinary."""
    pick = column("pick", "varchar", tests=("unique", relationship("t", "fee_typ_nm")))
    columns = [column("fee_typ_cd", "varchar"), column("fee_typ_nm", "varchar")]
    _ = data.run({"t": columns, "u": [pick]}, null_rate=0.0, counts={"u": 30})
    assert data.distinct("u", "pick") == 30


@pytest.mark.parametrize(
    ("columns", "code", "label"),
    [
        ({"acct_typ_cd": "varchar", "acct_typ_nm": "varchar"}, "acct_typ_cd", "acct_typ_nm"),
        ({"acct_typ_cd": "integer", "acct_typ_txt": "text"}, "acct_typ_cd", "acct_typ_txt"),
        ({"acct_typ_cd": "decimal(5,2)", "typ_desc": "text"}, "acct_typ_cd", "typ_desc"),
        ({"acct_typ": "varchar", "acct_typ_desc": "varchar"}, "acct_typ", "acct_typ_desc"),
        ({"card_type_code": "char(6)", "card_type_name": "text"}, "card_type_code",
         "card_type_name"),
        ({"br_cd": "varchar(2)", "br_nm": "varchar(9)"}, "br_cd", "br_nm"),
        ({"http_status_code": "integer", "http_status_text": "text"}, "http_status_code",
         "http_status_text"),
        ({"zip_cd": "varchar(5)", "zip_long_nm": "varchar"}, "zip_cd", "zip_long_nm"),
        ({"dr_cr_cd": "varchar(1)", "dr_cr_desc": "varchar"}, "dr_cr_cd", "dr_cr_desc"),
    ],
)  # fmt: skip
def test_pairs_in_any_table(data: Data, columns: Mapping[str, str], code: str, label: str) -> None:
    """A description is a function of the code next to it, NULL included."""
    _ = data.run({"t": list(starmap(column, columns.items()))}, null_rate=0.2)
    assert is_function(data, "t", code, label)
    assert data.distinct("t", label) >= 2


def test_pairs_agree_between_tables(data: Data) -> None:
    """Without a lookup, two tables still describe a code in the same way."""
    tables = {
        "a": [column("fee_typ_cd", "varchar"), column("fee_typ_desc", "varchar")],
        "b": [
            column("fee_typ_cd", "varchar(4)"),
            column("fee_typ_desc", "varchar", tests=("not_null",)),
        ],
        "c": [column("fee_typ_cd", "varchar", tests=(accepts("ATM", "WIRE_OUT"),)),
              column("fee_typ_desc", "varchar")],
    }  # fmt: skip
    _ = data.run(tables, rows=300)
    both = "SELECT fee_typ_cd AS k, fee_typ_desc AS v FROM raw."
    wrong = (
        f"SELECT count(*) FROM (SELECT k FROM ({both}a UNION ALL {both}b UNION ALL {both}c) "  # ruff: ignore[suspicious-sql-string-construction]
        "WHERE k IS NOT NULL GROUP BY k HAVING count(DISTINCT v) <> 1)"
    )
    assert data.number(wrong) == 0
    assert "Unknown" in values(data, "b", "fee_typ_desc")
    assert values(data, "c", "fee_typ_desc")[-1] == "Wire Out"


def test_description_that_a_check_wants(data: Data) -> None:
    """A check against NULL gives the rows without a code a description too."""
    columns = [column("fee_typ_cd", "varchar"), column("fee_typ_desc", "varchar")]
    report = data.run(
        {"t": columns}, null_rate=0.3, constraints={"t": [check("fee_typ_desc IS NOT NULL")]}
    )
    assert report.tables == {"s.t": 100}
    assert values(data, "t", "fee_typ_desc")[-1] == "Unknown"


def test_code_without_the_shape(data: Data) -> None:
    """The key of a lookup stays a code if there is no room for a different one in each row."""
    tables = {"fee_typ_lkp": [column("fee_typ_code", "varchar(1)")]}
    report = data.run(tables, counts={"fee_typ_lkp": 50})
    assert report.tables == {"s.fee_typ_lkp": 50}
    assert data.distinct("fee_typ_lkp", "fee_typ_code") <= 8
    assert "" not in values(data, "fee_typ_lkp", "fee_typ_code")


def test_pair_whose_code_lives_elsewhere(data: Data) -> None:
    """The best table for a code may not describe it."""
    tables = {
        "a": [column("fee_typ_cd", "varchar")],
        "b": [column("fee_typ_cd", "varchar"), column("fee_typ_desc", "varchar")],
    }
    _ = data.run(tables)
    assert is_function(data, "b", "fee_typ_cd", "fee_typ_desc")


def test_unique_codes_keep_rich_names(data: Data) -> None:
    """The names of branches stay real where each branch has its own code, and others use them."""
    branch = [column("br_cd", "varchar", tests=("unique", "not_null")), column("br_nm", "varchar")]
    report = data.run({"branch": branch, "acct": [column("br_cd", "varchar"), branch[1]]})
    assert report.generators["s.branch.br_nm"] == "city branch"
    wrong = (
        "SELECT count(*) FROM raw.acct AS a JOIN raw.branch AS b USING (br_cd) "
        "WHERE a.br_nm <> b.br_nm"
    )
    assert data.number(wrong) == 0
    tables = {"t": [column("acct_typ_cd", "varchar", tests=("unique",)), CODE_DESC[1]]}
    _ = data.run(tables, null_rate=0.0)
    assert is_function(data, "t", "acct_typ_cd", "acct_typ_desc")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("prod_nm", "Auto Loan"),
        ("acct_typ_nm", "Checking"),
        ("card_typ_desc", "Debit Card"),
        ("fee_typ_nm", "Fee Type 1"),
    ],
)
def test_names_of_things_are_not_people(data: Data, name: str, expected: str) -> None:
    """The name of a product or a type without a code next to it comes from a list."""
    _ = data.run({"t": [column(name, "varchar")]}, rows=300)
    assert expected in values(data, "t", name)
    assert data.distinct("t", name) <= 8


def test_role_meta(data: Data) -> None:
    """The meta of a table can make it a lookup, or turn the lookup off."""
    columns = [column("region_cd", "varchar"), column("region_nm", "varchar")]
    report = data.run({"areas": Table(columns, {"role": "lookup"})})
    assert report.tables == {"s.areas": 8}
    assert "s.areas: lookup (its meta says so)" in [str(d) for d in report.decisions]
    report = data.run({"region_lkp": Table(columns, {"role": "none"})})
    assert report.tables == {"s.region_lkp": 100}
    report = data.run({"lists": Table([column("x", "date")], {"role": "lookup"})})
    assert report.tables == {"s.lists": 100}
    assert any("no column identifies a code" in str(d) for d in report.decisions)


def test_impossible_metadata_still_fails(data: Data) -> None:
    """The shape does not hide an error in the user's own metadata."""
    tests = ("unique", accepts("A", "B"))
    with pytest.raises(ImpossibleConstraintError, match="only 2"):
        _ = data.run({"x_lkp": [column("x_cd", "varchar", tests=tests)]}, counts={"x_lkp": 5})
