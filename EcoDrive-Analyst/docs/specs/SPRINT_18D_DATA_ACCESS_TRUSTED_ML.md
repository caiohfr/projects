# Sprint 18D — Data Access and Trusted ML

## Boundary

Sprint 18D adds an explicitly configured, dependency-injected, read-only data
boundary to the existing API. The boundary does not change the global database
configuration, legacy fixture mode, Streamlit behavior, physical equations,
database schema, model behavior, or the existing stateless endpoints.

The API opens SQLite with `mode=ro`, enables `query_only`, accepts only internal
parameterized `SELECT` statements, and never initializes, migrates, seeds, or
writes a database. A database path, table name, raw SQL statement, model path,
artifact, or callable is never accepted from an HTTP client.

## Data endpoints

The following read-only list and detail resources are exposed:

- `/api/v1/data/vdes`
- `/api/v1/data/fuelcons`
- `/api/v1/data/tires`
- `/api/v1/data/components`

Each collection has typed filters, bounded offset/limit pagination,
deterministic ordering, and a corresponding `/{id}` detail route. Repository
translation preserves stored fields, canonical IDs and relationships, units,
provenance, and record status. Missing records are not replaced by mock data.

Schema validation and known client contract failures produce sanitized HTTP
422 responses. Missing records produce 404, unavailable configured resources
produce 503, and unexpected failures retain the sanitized 500 envelope.

## Repository-backed Quick Scenario

`/api/v1/repository/quick-scenarios/calculate` resolves a canonical `vde:<id>`
or `fc:<id>` identity from the injected repository. An `fc:` identity must have
an explicit stored parent VDE relationship; the API does not guess a baseline.
The route reuses the established Quick Scenario, Tire, PSE, efficiency, and
Vehicle Demand owners rather than duplicating their calculations.

The supported repository additions are canonical Tire DB selection, existing
CURRENT tire transformations, benchmark PSE, and combined Quick Efficiency.
Explicit PSE acceptance and the established one-time Technology Delta behavior
are preserved. Omitted source data remains distinguishable from source data
that is explicitly unavailable. Nested repository access uses the same injected
request dependency; it does not fall back to the process-global database.

## Trusted ML

The existing Powertrain ML mode is enabled only when the server supplies a
trusted model root and a read-only peer repository. Before deserialization, the
canonical manifest, SHA-256, and runtime compatibility checks still run. The
unchanged canonical inference and peer-analysis owners retain confidence,
explainability, and availability semantics.

Model assets and their manifest are packaged using the established resource
strategy. HTTP clients cannot choose a model or peer database, and responses
do not expose local filesystem paths. Missing model assets or peer data produce
explicit availability information and warnings; they never fabricate an
estimate.

## Compatibility and exclusions

- Existing stateless Sprint 18C routes remain database-independent.
- Streamlit retains its established global adapters and defaults.
- Existing Core entry points remain compatible because injected rows and
  repositories are optional and default to their prior behavior.
- No persistence endpoint, authentication, Docker work, schema migration,
  dependency-pin change, physical formula, or model retraining is included.
