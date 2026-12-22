# dbt-dataset-gen

Fill the raw sources of a dbt project with realistic fake data. Staging models and dbt tests can
then run against a local or CI DuckDB. It reads `target/manifest.json`, finds the sources declared
under `models/staging`, and writes one table per source using the DuckDB
[fakeit](https://github.com/tobilg/duckdb-fakeit) extension.

At least, the data satisfies the metadata:

- Types, `varchar(n)`/`char(n)` lengths and nullability.
- Tests on sources and staging models: `not_null`, `unique`, `accepted_values`, `relationships`
  and `unique_combination_of_columns`.
- Contract constraints: `not_null`, `unique`, `primary_key`, `foreign_key`, and `check` as best
  effort.

At most, it looks real. Sources rarely declare every key. Names fill the gaps: ids join, histories have one current row, balances walk from day to day.

## Quick start

```bash
uv add --dev git+https://github.com/tylerriccio33/dbt-dataset-gen
dbt parse
dbt-dataset-gen generate --target test.duckdb --rows 500
dbt build --target test
```

```python
from dbt_dataset_gen import generate

report = generate(".", "test.duckdb", rows=500, rows_per_table={"shop.orders": 2000})
```

## How names shape the data

Names match across case, style and the usual abbreviations: `accountId` and `ACCT_ID` are
`account_id`. Neighbours settle the ambiguous ones, so `curr_cd` is a currency and `curr_ind`
tells whether a row is current. Guesses are best effort. A wrong one is no worse than none, and
you can correct it.

### Columns

| Column | Data |
| --- | --- |
| Last word is `id` | Never NULL. Unique in its own table, and repeats in the others. |
| Words in front of a known id, like `orig_txn_id`, `mgr_emp_id` | Ids of that id's home. May be NULL. In its own table, an earlier row or NULL. |
| Last word is `cd` | About eight codes. Real ones for usual banking words, like `CHK` and `SAV` in `acct_typ_cd`, else `TYP1`. |
| `acct_typ_desc`, `_nm` or `_txt` next to `acct_typ_cd` | The description of the code, the same in every table. |
| `*_ind`, `*_flg`, `*_flag`, `*_yn`, `*_sw`, `is_*`, `has_*` | `Y`/`N` in text, 1/0 in numbers. `dr_cr_ind` holds `D`/`C`. A flag takes the `accepted_values` of its namesake. |
| Dates of one lifecycle, like `appl_dt`, `open_dt`, `close_dt` | In that order. Closing and deletion dates are mostly NULL. |
| A result, like `ext_amt` for `qty * unit_price` | That result where its inputs have values. |
| Same name in several tables | One table is the home, and the others reuse its values. |

Ids and codes take all the values they can from the home. Unique columns add their own once those
run out. Other columns, like `email` or `amount`, reuse a value about 80% of the time. Repeating
ids and codes favour a few values: the top tenth of 1,000 accounts holds about half of 10,000
transactions. An event never comes before its account opened, and not after its close. A child is
not created before its parent.

The home is a table with a declared key on the column. Next comes a table named after it, like
`accounts` for `account_id`, and then the one with the most rows. An id belongs to the table named
after it, and a bare `id` belongs to every table.

An id that ends in another id refers to the home of the longest one, whatever the words in front.
So `opened_by_emp_id` holds ids of `emp`. It may refer to its own table, like `parent_acct_id` in
`acct`, or `parent_id` next to a bare `id`. It then names an earlier row, never its own, so
parents form no cycles. At least 80% are NULL. A `null_rate` in the meta, or `--null-rate 0`,
changes that. `from_acct_id` and `to_acct_id` differ in each row, and so do `dr_`/`cr_` and
`src_`/`tgt_`.

An id keeps its usual values when tests, constraints or meta decide it. So it does when its type
cannot hold the ids, or its home must come later. So it does for a `not_null` self reference.

An id repeats in its own table in four cases:

- It has a relationship to another source, or accepted values.
- A composite key holds it.
- The table is a slowly changing dimension.
- The type is too small (`RepeatingIdWarning`).

### Tables

Words like `raw`, `stg`, `tbl`, `dim` and dates or versions do not matter, so `STG_ACCT_HIST` is the
history of `acct`. Vague words, like `map` or `item`, need columns that agree.

| Role | Row | Rule |
| --- | --- | --- |
| `entity`, `dim_acct` | A thing. | Own id. |
| `event`, like `txn`, `fact_payment` | Something that happened. | Five times `--rows`. |
| `lookup`, like `acct_typ_lkp`, `ref_country` | A code. | One row per code, so joins neither lose nor repeat rows. |
| `copy`, like `acct_vw`, `acct_bkp_20240101` | A row of another table. | Same rows and columns as its base. |
| `history`, like `acct_hist`, `acct_scd` | A version of a thing. | About three versions per base id, none overlapping, one current. |
| `periodic`, like `acct_bal_dly`, `loan_eom` | A thing on a date. | One row per thing and period, without gaps. |
| `bridge`, like `cust_acct_xref` | A pair of things. | Each pair once. |
| `detail`, like `order_dtl`, `invoice_line` | A line of a thing. | Lines 1 to n per parent. |
| `aggregate`, like `txn_smry`, `acct_mtd` | A group of its detail table. | Totals equal a GROUP BY. |

Only the table of the thing owns its id. The last six roles repeat it, or copy it. Lookups,
periodic, history, detail and bridge tables keep their own size, and `rows_per_table` always wins.

- **Lookup.** The other tables use only its codes. It holds the accepted values if a test on
  either side lists them. A relationship gives it the values of the parent. It grows if a unique
  column needs more codes, like `TYP9`. `--rows` does not change its size. A table like `ref_code`
  has a code type next to the code. It holds all the codes without a lookup of their own.
- **Copy.** With `rows_per_table` below the rows of the base, it has the first ones. With more, or
  without its base among the sources, it is an ordinary table. A view of a history has the rows of
  the history.
- **History.** `--rows 1000` gives about 3000 rows. `rows_per_table` is met exactly. Without a
  base, it makes its own ids, one for about three rows. Starts strictly increase and none lies
  ahead. The first is not before the base row opened. A `DATE` ends the day before the next
  version starts, and a `TIMESTAMP` ends when it starts. Only the last version is current. Its end
  is NULL, or `9999-12-31` if the column is not nullable. Its flag says yes, the others no.
  Counters like `ver_no` count 1 to n. The last version equals the base row, earlier ones differ in
  some codes, names or amounts. Ids, keys and dates of birth never change. Keys of rows, like
  `acct_hist_id` or `dbt_scd_id`, differ in every row.
- **Periodic.** The thing comes from its base, found by name or by id. `GL_BAL_MTHLY` with
  `GL_ACCT_ID` is about `GL_ACCT`. Without a base, it makes its own ids. With no id, as in
  `daily_fx_rate`, the things are codes. The step is a day, a week, a month, a quarter or a year,
  as the name says. Days are business days if the name says `bus`, `business` or `wkday`. A month
  ends on its last day, or starts on the first if the column says `start` or `begin`. The period
  can be a date, a timestamp, an integer like `20240131`, or text. The latest period is yesterday,
  or the last one over. Default rows are every thing over 10 periods (8 quarters, 5 years).
  Things that opened later (`open_dt`) start then. Measures like `bal_amt` walk in small steps and
  stay positive unless the name says `net`, `pnl`, `chg` or `change`. The latest balance is the
  base's current balance, if it has one like `curr_bal_amt`.
- **Bridge.** Each id comes from its home. Most ids of the larger side have one partner, some two
  or three. A bridge between a table and itself never pairs an id with itself. Ids without a home
  get made numbers. More rows than pairs make an ordinary table. Only the first two ids pair.
- **Detail.** Every parent has at least one line, about three on average, a few many. The line
  number is `line_nbr`, `ln_no`, `seq_nbr`, `item_nbr`, or `line_id` next to another id. Parent
  and line number are unique together. With fewer rows than parents, the first parents get a line.
- **Aggregate.** It groups the ids, codes and periods (`txn_month`, `month_end_dt`) that it shares
  with its detail table. Else the detail is the largest table that has its ids. Counts, sums, averages,
  extremes and dates (`txn_cnt`, `tot_amt`, `last_txn_dt`) equal the detail. With `rows_per_table`
  set, or no shared column, it gets usual values.

A plain table may still derive from another by its columns, like `acct_curr`, `crm_acct` or
`ACCT_FINAL` from `acct`. It needs the id of the other table and three columns besides audit ones
like `load_dt`. It also shares a column that is no id and not as common as `name`. The columns
that it adds decide the role. None, or only audit ones, make a copy. A period column makes it
periodic. Versions make a history. Any other column of its own means no relation.

Two tables may fit as each other's base. The one that the id names wins. Next come the one
without a marker word, more rows asked for, and more columns. A shorter name and the first name
are last.

### What wins

1. Tests and constraints, except that an id is never NULL.
2. `meta.dataset_gen`. An id with a numeric `min`, `max` or `fakeit` keeps that range and may
   repeat.
3. Lifecycle dates stay in order, so an end date that moves after its start may match fewer rows.
4. The name rules above. A lookup whose metadata rules out one row per code is an ordinary table.

Where metadata rules a column out, it keeps its usual values and the report says why. A history
with no id, or nothing to tell its versions apart, is an ordinary table. So is one with more
versions per id than its dates have days.

## See and correct the guesses

`-v` prints each conclusion with its evidence to stderr. `-vv` adds the rejected guesses and
their scores.

```text
shop.acct_hist: history (eff_dt starts validity; end_dt ends it; curr_ind flags the current row)
shop.acct_typ_lkp: lookup (lkp marks one; one row per acct_typ_cd; acct_typ_desc describes it)
shop.txn.acct_id: takes values from shop.accounts.account_id (that table is named after it)
```

In Python, read `report.decisions` or the `dbt_dataset_gen` logger.

If the names mislead, say so in the meta of the source table. `role` is one of the roles above, or
`none` to turn the rules off. `base` alone keeps the role of the name, or makes a copy. A base
cycle that only meta forms is an error.

```yaml
meta: {dataset_gen: {role: history, base: shop.acct}}
```

Override a column the same way:
`meta: {dataset_gen: {fakeit: "contact_email", null_rate: 0.0, min: 0, max: 10}}`. You can name
any of the 120 fakeit functions.

## Optional catalog

The manifest is the only input you need. If `target/catalog.json` exists (from `dbt docs generate`),
or you pass `--catalog` (`catalog_path=` in Python), its `sources` fill the gaps:

- A column with no `data_type` takes the catalog type. A declared type always wins.
- Columns that the manifest lacks join it, in catalog order.
- A source that is a `VIEW` counts as evidence for a copy. A name marker or meta still decides.
- If half the tables have a row count, their ratios scale `--rows` (the median table gets `--rows`).
  `rows_per_table` wins.

Without the default file, nothing changes. An explicit file that is missing, or any malformed one,
raises an error.

## Notes and limits

- Output is not reproducible: fakeit has no seed.
- The library ignores `source.database`. Tables go to `<schema>.<identifier>` in the target
  database, which matches dbt-duckdb's default `source()` resolution.
- Requires `duckdb==2.0.0`: the community fakeit build only loads on the exact DuckDB version of its
  build.
- Columns without `data_type` get a type guessed from the name and an `UntypedColumnWarning`.
- Self-referencing or cyclic relationships declared between sources are not supported. Ids like
  `parent_acct_id` refer to their own table by name alone.
- Two-column periods (year plus month) are not handled.
- Tests on a model also apply to its source. The model must have one parent and pass the column
  through unchanged. That covers `col`, `col as alias`, `cast(col as ...) as alias` and
  `col::type`.
