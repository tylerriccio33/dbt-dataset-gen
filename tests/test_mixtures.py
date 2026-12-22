"""Random mixes of names, types, tests and row counts."""

import warnings
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pytest
from hypothesis import given
from hypothesis import strategies as st

from dbt_dataset_gen import ImpossibleConstraintError, generate
from tests.helpers import Spec, Test, check, column, relationship, unique_set, write_manifest
from tests.test_lookups import accepts

THINGS = ("acct", "cust", "txn", "acct_typ", "Product_Type", "prod", "txn_sts", "code", "region")
AFFIXES = ("{}", "{}_hist", "{}_lkp", "ref_{}", "{}_dly", "stg_{}", "{}_bkp", "cust_{}_xref",
           "{}_dtl", "{}_smry", "LKP_{}", "fact_{}", "{}_summary", "{}s", "{}_vw", "{}_scd",
           "{}_audit", "{}_hist_vw", "STG_{}_HIST", "{}_bkp_2024", "{}_bal_dly", "{}_mthly",
           "{}_eod", "{}_snap", "dly_{}", "daily_{}_rate", "GL_{}_MTHLY", "{}_xref", "{}_map",
           "{}_rel", "{}_assoc", "{}_brdg", "{}_line", "{}_item", "{}_ln", "{}_detail",
           "{}_ytd", "{}_mtd", "evt_{}", "{}_log", "{}_curr", "crm_{}", "{}_extract", "wrk_{}",
           "{}_FINAL", "{}_t2")  # fmt: skip
NAMES = ("{}_id", "{}_cd", "{}_code", "{}_desc", "{}_nm", "{}_key", "{}", "id", "cd", "desc",
         "code_type", "code", "eff_dt", "end_dt", "curr_ind", "bal_amt", "line_no", "load_ts",
         "{}_DESC", "acct_typ_cd", "acct_typ_desc", "name", "valid_from", "valid_to",
         "version_nbr", "ver_no", "seq", "{}_hist_id", "{}_sk", "dbt_scd_id", "dbt_valid_from",
         "dbt_valid_to", "dbt_updated_at", "current_flag", "is_current", "load_dt", "created_at",
         "open_dt", "EFF_DT", "END_TS", "audit_ts", "as_of_dt", "snap_dt", "business_dt",
         "period_end_dt", "mth_end_dt", "rpt_dt", "yr_mth", "period_cd", "ccy_cd", "line_nbr",
         "ln_no", "seq_nbr", "item_nbr", "line_id", "{}_dtl_id", "related_{}_id", "{}_xref_id",
         "net_chg_amt", "pnl_amt", "int_rt", "curr_bal_amt", "ledger_bal", "position_amt",
         "rel_typ_cd", "tot_amt", "orig_{}_id", "parent_{}_id", "from_{}_id", "to_{}_id",
         "qty", "unit_price", "ext_amt", "principal_amt", "interest_amt", "tot_pmt_amt",
         "avail_bal", "hold_amt", "txn_cnt", "txn_month", "last_txn_dt", "close_dt", "txn_dt",
         "dr_{}_id", "cr_{}_id", "prev_{}_id", "parent_id", "ORIG_{}_ID", "mgr_{}_id")  # fmt: skip
TYPES = ("integer", "varchar", "varchar(1)", "varchar(3)", "char(4)", "decimal(4,1)", "tinyint",
         "date", "timestamp", "boolean", "bigint", None, "decimal(12,2)", "varchar(10)", "double",
         "smallint", "timestamptz", "varchar(6)")  # fmt: skip
COUNTS = (0, 1, 3, 12)


type Schema = tuple[dict[str, list[Spec]], dict[str, int], dict[str, list[Mapping[str, object]]]]


@st.composite
def schemas(
    draw: st.DrawFn,
) -> Schema:
    """Return tables with columns and tests, some row counts and some unique sets."""
    tables: dict[str, list[Spec]] = {}
    sets: dict[str, list[Mapping[str, object]]] = {}
    picked = st.lists(
        st.tuples(st.sampled_from(AFFIXES), st.sampled_from(THINGS)), min_size=1, max_size=4
    )
    for affix, thing in draw(picked):
        table = affix.format(thing)
        if table.lower() in {t.lower() for t in tables}:
            continue
        specs: dict[str, Spec] = {}
        for pattern in draw(st.lists(st.sampled_from(NAMES), min_size=1, max_size=6)):
            name = pattern.format(draw(st.sampled_from([thing, "acct_typ", "acct"])))
            data_type = draw(st.sampled_from(TYPES))
            specs[name.lower()] = column(name, data_type, tests=draw(_tests(data_type, tables)))
        tables[table] = list(specs.values())
        if len(specs) > 1 and draw(st.booleans()):
            names = [str(c["name"]) for c, _ in tables[table][:2]]
            wide = [
                c["data_type"] in {"integer", "bigint", "date", "varchar", None}
                and not any(isinstance(t, tuple) for t in tests)
                for c, tests in tables[table][:2]
            ]
            if all(wide):
                sets[table] = [unique_set(*names)]
        if draw(st.booleans()):
            name = str(tables[table][0][0]["name"])
            sets.setdefault(table, []).append(check(f'"{name}" IS NOT NULL'))
    counts = {t: draw(st.sampled_from(COUNTS)) for t in tables if draw(st.booleans())}
    return tables, counts, sets


def _tests(
    data_type: str | None, tables: dict[str, list[Spec]]
) -> st.SearchStrategy[tuple[Test, ...]]:
    options: list[tuple[Test, ...]] = [(), (), (), ("not_null",)]
    if data_type in {"integer", "bigint", "varchar"}:
        options += [("unique",), ("unique", "not_null")]
    if data_type in {"varchar", "varchar(3)", "char(4)"}:
        options += [(accepts("A", "B", "C9"),)]
    if data_type in {"integer", "varchar"}:
        options += [(accepts(1, 2, 30),)]
    same = [
        (relationship(table, str(c["name"])),)
        for table, columns in tables.items()
        for c, _ in columns
        if c["data_type"] == data_type and data_type is not None
    ]
    return st.sampled_from([*options, *same])


def _neutral(schema: Schema) -> Schema:
    """Return the same schema with names that say nothing."""
    tables, counts, sets = schema
    table_names = {t: f"t{i}" for i, t in enumerate(tables)}
    names = {
        t: {str(c["name"]): f"x{i}" for i, (c, _) in enumerate(columns)}
        for t, columns in tables.items()
    }

    def renamed(test: Test) -> Test:
        if isinstance(test, str) or test[0] != "relationships":
            return test
        parent = str(test[1]["to"]).split("'")[3]
        return relationship(table_names[parent], names[parent][str(test[1]["field"])])

    def moved(table: str, constraint: Mapping[str, object]) -> Mapping[str, object]:
        if constraint["type"] == "check":
            name = str(constraint["expression"]).split('"')[1]
            return check(f'"{names[table][name]}" IS NOT NULL')
        # The only sets are those of the first two columns.
        return unique_set(*list(names[table].values())[:2])

    return (
        {
            table_names[t]: [
                ({**c, "name": names[t][str(c["name"])]}, tuple(map(renamed, tests)))
                for c, tests in columns
            ]
            for t, columns in tables.items()
        },
        {table_names[t]: n for t, n in counts.items()},
        {table_names[t]: [moved(t, c) for c in found] for t, found in sets.items()},
    )


def _generate(schema: Schema, rows: int, null_rate: float) -> None:
    """Generate into memory, which validates the data, and check the row counts asked for."""
    tables, counts, sets = schema
    with duckdb.connect() as conn, TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = conn.execute("LOAD fakeit")
        report = generate(
            target=conn,
            manifest_path=write_manifest(Path(folder), tables, sets),
            rows=rows,
            rows_per_table={f"s.{t}": n for t, n in counts.items()},
            null_rate=null_rate,
        )
    assert {t: report.tables[f"s.{t}"] for t in counts} == counts


@given(schema=schemas(), rows=st.sampled_from(COUNTS), null_rate=st.sampled_from([0.0, 0.1]))
def test_no_inference_breaks_generation(
    fakeit_installed: None, schema: Schema, rows: int, null_rate: float
) -> None:
    """Whatever the names suggest, every declared test holds.

    Some schemas are impossible, but then they also are with names that say nothing.
    """
    del fakeit_installed
    try:
        _generate(schema, rows, null_rate)
    except ImpossibleConstraintError:
        with pytest.raises(ImpossibleConstraintError):
            _generate(_neutral(schema), rows, null_rate)
