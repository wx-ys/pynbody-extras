# ADR-032 · Flat feature packages and SQL backends

2026-12-20 · FEAT-0033 · The maintainer chose to remove the core directory and old import paths and requested tests on both backends. Merged in [PR #72](https://github.com/wx-ys/pynbody-extras/pull/72).

## Package ownership

Merge the short calculate module and the implementation package into
`pynbodyext.calculate`. Move SubLink to `pynbodyext.sublink`. Move
`SQLAlchemyResultStore` to `pynbodyext.sql`. Keep the ResultStore contract,
in-memory implementation and codec in calculate. Both ORM and Database depend
on the SQL adapter. No SQL dependency belongs in scientific code. [ADR-105](0105-single-distribution.md)
now assigns all installed files to the root `pynbodyext` distribution.

Consolidate the runtime entry in engine (SPIKE-0004) and give Study and Database
shared receipt types so neither module has to import the other in a cycle.
Update executable layer tests and their directed edge inventory in the same change.

## SQL policy

Database accepts local paths and SQLAlchemy URLs. Resolve the backend once per
engine, with explicit injection for extensions. Keep connection policy, schema
initialization, snapshot and registration transactions, bind limits and conflict
handling in the SQL package. Local maintenance belongs to SQLite. PostgreSQL
uses a separate optional driver. Keep the same receipt, codec and recovery
protocol on both engines. One database still owns its metadata and payload joins.

A backend is selected by URL or an explicit `backend=` argument and attached
to the owned SQLAlchemy Engine. A global registry would allow one caller to
change the policy for a different database in the same process. The per-engine
choice also reaches repository sessions and metadata queries. Each dialect
implements [SQLBackend](../../pynbodyext/sql/base.py). Third-party adapters
must support the SQLAlchemy operations used by the repository, including
`RETURNING`. A non-relational adapter can implement ResultStore separately.

A SQLite write reservation uses `BEGIN IMMEDIATE`. PostgreSQL uses a
transaction-scoped advisory lock shared by registrations in the same schema.
Concurrent metadata writes can therefore wait for one another. Particle IO and
calculator execution happen outside these transactions. PostgreSQL queries
that span multiple pages use a repeatable read snapshot. A single upsert
publishes the current pointer in the immutable version's transaction.

## Migration

Replace `pynbodyext.core.calculate` with `pynbodyext.calculate` and
`pynbodyext.core.sublink` with `pynbodyext.sublink`. Import the SQL adapter
from `pynbodyext.sql`. There are no forwarding modules. Existing explicit
signature names remain authoritative. Six explicit names are stored identifiers
for Bin1D, BinND, Pipeline, LambdaProperty, TransformChain and TransformPlan.
Their resolver maps the identifiers to the new package without recreating
the old Python import path. A class that uses its module path as
its default signature name can have a new key after the move. No implicit
rewriting of historical recipes, references or databases is performed.
