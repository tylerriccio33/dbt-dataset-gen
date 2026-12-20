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
| Last word is `cd` | About eight codes. `country_cd`, `state_cd`, `currency_cd`, `zip_cd` and `language_cd` use real ones. |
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

Ids also repeat in their own table in these cases:

- The column has a relationship to another source, or accepted values.
- A composite key contains the column. Another column then counts up within each id.
- The table is a slowly changing dimension. It has a start of validity, like `effective_date` or
  `valid_from`. It also has a load date, an end of validity or a current flag.
- The type holds too few values, or a check constraint limits the column. You get a
  `RepeatingIdWarning`.

A flag takes the `accepted_values` of a column with the same name in another table, if there are any.

The strongest rule wins, in this order:

1. Tests and constraints, except that an id is never NULL.
2. `meta.dataset_gen`. An id with a numeric `min`, `max` or `fakeit` keeps that range and may repeat.
3. Lifecycle dates stay in order, so an end date that moves after its start may match fewer rows.
4. The name rules above.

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
shop.txn.acct_id: takes values from shop.accounts.account_id (that table is named after it)
```

In Python, read `report.decisions` or the `dbt_dataset_gen` logger.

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
- Self-referencing or cyclic relationships between sources are not supported.
- Tests on a model also apply to its source. The model must have one parent and pass the column
  through unchanged. That covers `col`, `col as alias`, `cast(col as ...) as alias` and
  `col::type`.
