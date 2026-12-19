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
