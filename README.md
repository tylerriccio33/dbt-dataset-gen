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

At most, it looks real: column names pick fakeit generators (`email`, `phone_number`,
`card_number`, `city`, ...).

## How names shape the data

Sources rarely declare every key, so column names fill the gaps. Names match across case, style
and the usual abbreviations: `accountId` and `ACCT_ID` are `account_id`. Neighbours settle the
ambiguous ones, so `curr_cd` is a currency and `curr_ind` tells whether a row is current.

| Column | Data |
| --- | --- |
| Last word is `id` | Never NULL. Unique in its own table, and repeats in the others. |
| Words in front of a known id, like `orig_txn_id`, `mgr_emp_id`, `ship_to_addr_id` | Ids of that id's home. May be NULL. In its own table, an earlier row or NULL. |
| Last word is `cd` | About eight codes. They are real ones for usual banking words, like `CHK` and `SAV` in `acct_typ_cd`, and else like `TYP1`. |
| `acct_typ_desc`, `_nm` or `_txt` next to `acct_typ_cd` | The description of the code, like `Checking`. Every table describes a code in the same way. |
| `*_ind`, `*_flg`, `*_flag`, `*_yn`, `*_sw`, `is_*`, `has_*` | `Y`/`N` in text, 1/0 in numbers. `dr_cr_ind` holds `D`/`C`. |
| Dates of one lifecycle, like `appl_dt`, `open_dt` and `close_dt` | In that order. Closing and deletion dates are mostly NULL. |
| Same name in several tables | One table is the home, and the others reuse its values. |

Ids and codes take all the values they can from the home table. Unique columns add their own once
those run out. Other columns, like `email` or `amount`, reuse a value about 80% of the time.

The home is a table with a declared key on the column. Next comes a table named after it, like
`accounts` for `account_id`, and then the one with the most rows.

An id belongs to the table named after it, and a bare `id` belongs to every table. Without such a
table, it belongs to the home, unless the home has another id as its key. So `transactions.account_id`
repeats ids of `accounts`.

An id that ends in another id refers to the home of the longest one, whatever the words in front.
So `opened_by_emp_id` holds ids of `emp`. `gl_acct_id` holds ids of `acct`, unless a table owns
`gl_acct_id`. Words like `parent`, `orig`, `from` or `by` only make the report clearer.

Such an id may also refer to its own table, like `parent_acct_id` in `acct`. So does `parent_id`
next to a bare `id`. Then it names an earlier row, never the row itself. So parents form no
cycles. Most rows have no parent, so at least 80% are NULL. A `null_rate` in the meta, or
`--null-rate 0`, changes that. `from_acct_id` and `to_acct_id` differ in each row. So do `dr_` and
`cr_`, or `src_` and `tgt_`.

Some columns keep their usual values instead. Tests, constraints and meta decide that, and so do
types that cannot hold the ids. A home that must come later does too. So does a `not_null` test on a
reference to its own table: its first row has nothing before it.

Ids also repeat in their own table in these cases:

- The column has a relationship to another source, or accepted values.
- A composite key contains the column. Another column then counts up within each id.
- The table is a slowly changing dimension. It has a start of validity, like `effective_date` or
  `valid_from`. It also has a load date, an end of validity or a current flag.
- The type holds too few values, or a check constraint limits the column. You get a
  `RepeatingIdWarning`.

### What a table is

Table names count as well. Words like `raw`, `stg`, `tbl`, `dim` and dates or versions do not
matter, so `STG_ACCT_HIST` is the history of `acct`. Vague words, like `map` or `item`, need columns
that agree.

| Role | One row is |
| --- | --- |
| `entity`, like `dim_acct` | A thing. |
| `event`, like `txn`, `fact_payment` | Something that happened. |
| `lookup`, like `acct_typ_lkp`, `ref_country`, `product_type` | A code. |
| `copy`, like `acct_vw`, `acct_bkp_20240101` | A row of another table. |
| `history`, like `acct_hist`, `acct_scd` | A version of a thing. |
| `periodic`, like `acct_bal_dly`, `loan_eom` | A thing on a date. |
| `bridge`, like `cust_acct_xref` | A pair of things. |
| `detail`, like `order_dtl`, `invoice_line` | A line of a thing. |
| `aggregate`, like `txn_smry`, `acct_mtd` | One row per group of its detail table. |

Only the table of the thing itself owns its id. The last six roles repeat it, or copy it.

A lookup has one row per code, so joins to it neither lose nor repeat rows. The other tables use
only its codes. It holds the accepted values if a test on either side lists them. With a relationship,
it holds the values of the parent. It grows if a unique column needs more codes. A table like
`ref_code` has a code type next to the code. It holds all the codes without a lookup of their own.

A copy has the rows of its base, and it takes every column that the base has, row by row. The other
columns get usual values. With `rows_per_table` below the rows of the base, it has the first ones.
With more, or without its base among the sources, it is an ordinary table. A view of a history has
the rows of the history.

A history has about three versions of each id of its base. With 1000 accounts, `--rows 1000` gives
about 3000 rows. Every id has a version. `rows_per_table` is met exactly, spread over as many ids
as fit. Without a base, the history makes its own ids, one for about three
rows. Within an id:

- Versions follow each other without overlap. Starts strictly increase and none lies ahead.
  The first is not before the day the base row opened or came to be. A `DATE` ends the day before the next
  version starts, and a `TIMESTAMP` ends when it starts. Load and update times are not before
  their version starts.
- Only the last version is current. Its end is NULL, or `9999-12-31` if the column may not be NULL.
  Its flag says yes and all others no. Counters like `version_nbr`, `ver_no` and `seq` count 1 to n.
- The last version equals the base row. Earlier ones differ from it in some codes, names or
  amounts. Ids, keys and dates of birth never change.
- Keys of rows, like `acct_hist_id`, `acct_sk` and `dbt_scd_id`, differ in every row.

Where metadata rules a column out, it keeps its usual values, and the report says why. A history
without an id is an ordinary table that repeats its ids. So is one with nothing to tell its
versions apart. So is one with more versions for each id than its dates have days.

A periodic table has one row per thing per period, like `acct_bal_dly` with `as_of_dt`. The
thing comes from its base, found by name or by its id: `GL_BAL_MTHLY` with `GL_ACCT_ID` is about
`GL_ACCT`. Without a base, the table makes its own ids. With no id, as in `daily_fx_rate`, the
things are codes.

- The step is a day, a week, a month, a quarter or a year, as the name says. Days are business
  days if the name says `bus`, `business` or `wkday`. A month ends on its last day, or starts on
  the first if the column says `start` or `begin`. The period can be a date, a timestamp, an
  integer like `20240131` or `202401`, or text. The latest period is yesterday, or the last one
  that is over. None lies ahead.
- Default rows are every thing of the base over 10 periods. A step with fewer usual periods has
  those: 8 quarters or 5 years. `rows_per_table` is met exactly, with fewer things or fewer periods. Things that opened later (`open_dt`) start when they opened.
- Measures like `bal_amt` walk from period to period in small steps, and sometimes stand still.
  They are not negative, unless the name says `net`, `pnl`, `chg` or `change`. The latest value
  of a balance is the current balance of the base, if it has one like `curr_bal_amt`.
- The thing and its period are unique together. A table without a period column, or with a test
  that rules the shape out, is an ordinary table.

A bridge has each pair of two ids once, each id from its home table. Most ids of the larger side
have one partner, some have two or three, and not every id appears. A bridge between a table and
itself never pairs an id with itself. Ids without a home table get made numbers. More rows than
there are pairs make an ordinary table, and the report says why. Other ids than the first two
keep their usual values.

A detail has lines for each id of its header table, like `txn_dtl` for `txn`. Every parent has
at least one line, about three on average. Most have few and a few have many. The line number
counts 1 to n for each parent. Its name is `line_nbr`, `ln_no`, `seq_nbr`, `item_nbr`, or
`line_id` next to another id. The parent and the line number are unique together, and an id of
its own, like `txn_dtl_id`, is unique. `rows_per_table` is met exactly. With fewer rows than
parents, the first parents get one line. Without a base, the table makes its own parents.

An aggregate groups the ids, codes and periods (`txn_month`, `month_end_dt`) that it shares with its
detail table. Without a name that points to the detail, it takes the largest table that has its ids.
Its measures (`txn_cnt`, `tot_amt`, `avg_amt`, `last_txn_dt`) equal a GROUP BY of the detail. With
`rows_per_table` set, or no shared column, it gets usual values instead.

Three more rules apply to every table. Names can call a column a result. `qty * unit_price` is
`ext_amt`, and `orig - paid` is `remaining`. Each row then
holds that result, unless a test, constraint, meta or reference decides the column. Repeating ids and
codes favour a few values. The top tenth of 1,000 accounts holds about half of 10,000 transactions.
An event never comes before its account opened, and not after the close if there is one.
A child is not created before its parent.

Event tables (`txn`, `pmt`, `fact_`, `evt`, `log`) have five times `--rows`. Lookups, periodic,
history, detail and bridge tables keep their own size, and `rows_per_table` always wins.

A table that the name leaves plain may still derive from another by its columns. So `acct_curr`,
`crm_acct` or `ACCT_FINAL` may copy `acct`. Such a table needs the id of the other table. It needs
three columns besides audit ones like `load_dt` or `src_sys_cd`. And it shares a column that is no
id and not as common as `name` or `status_cd`.

The columns that it adds decide the role. None, or only audit columns, make a copy, and so do
fewer columns. A period column makes it periodic. A history by its columns gets the other table
as its base. Any other column of its own means no relation.

Two tables may each fit as the base of the other. Then the base is the one that its id names. Next
come the one without a marker word, the one with more rows asked for, and more columns. Last come a shorter name and the first name. A word in the name, a base found by name
and the meta always win. The report lists every match and every candidate that lost. Each has a
score: the weighed share of the smaller table that both have.

If the names mislead, say so in the meta of the source table. `role: none` turns the rules off:
`meta: {dataset_gen: {role: history, base: shop.acct}}`.

A flag takes the `accepted_values` of a column with the same name in another table, if there are any.

The strongest rule wins, in this order:

1. Tests and constraints, except that an id is never NULL.
2. `meta.dataset_gen`. An id with a numeric `min`, `max` or `fakeit` keeps that range and may repeat.
3. Lifecycle dates stay in order, so an end date that moves after its start may match fewer rows.
4. The name rules above. A lookup whose metadata rules out one row per code is an ordinary table.

`--rows` does not change the size of a lookup, but `rows_per_table` does. With more rows than known
codes, it gets codes like `TYP9`.

## Install

```bash
uv add --dev git+https://github.com/tylerriccio33/dbt-dataset-gen
```

## Quick example

```bash
dbt parse
dbt-dataset-gen generate --target test.duckdb --rows 500
dbt build --target test
```

```python
from dbt_dataset_gen import generate

report = generate(".", "test.duckdb", rows=500, rows_per_table={"shop.orders": 2000})
```

## See what the names decided

`-v` prints each conclusion with its evidence to stderr. `-vv` adds the rejected guesses.

```text
shop.acct_hist: history (eff_dt starts validity; end_dt ends it; curr_ind flags the current row)
shop.acct_typ_lkp: lookup (lkp marks one; one row per acct_typ_cd; acct_typ_desc describes it)
shop.txn.acct_id: takes values from shop.accounts.account_id (that table is named after it)
```

In Python, read `report.decisions` or the `dbt_dataset_gen` logger.

## Optional catalog

The manifest is the only input you need. If `target/catalog.json` exists (from `dbt docs generate`),
or you pass `--catalog` (`catalog_path=` in Python), its `sources` fill the gaps:

- A column with no `data_type` takes the catalog type. A declared type always wins.
- Columns that the manifest lacks join it, in catalog order.
- A source that is a `VIEW` counts as evidence for a copy. A name marker or meta still decides.
- If half the tables have a row count, their ratios scale `--rows` (the median table gets `--rows`).
  `rows_per_table` wins.

Without the default file, nothing changes. An explicit file that is missing, or any malformed one, raises an error.

## Notes

- Override a column's generator in the source YAML:
  `meta: {dataset_gen: {fakeit: "contact_email", null_rate: 0.0, min: 0, max: 10}}`.
  You can name any of the 120 fakeit functions.
- Output is not reproducible: fakeit has no seed.
- The library ignores `source.database`. Tables go to `<schema>.<identifier>` in the target
  database, which matches dbt-duckdb's default `source()` resolution.
- Requires `duckdb==2.0.0`: the community fakeit build only loads on the exact DuckDB version of its
  build.
- Columns without `data_type` get a type guessed from the name and an `UntypedColumnWarning`.
- Self-referencing or cyclic relationships declared between sources are not supported. Ids like
  `parent_acct_id` refer to their own table by name alone.
- Tests on a model also apply to its source. The model must have one parent and pass the column
  through unchanged. That covers `col`, `col as alias`, `cast(col as ...) as alias` and
  `col::type`.
