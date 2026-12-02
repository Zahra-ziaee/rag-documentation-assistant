# SQL Handbook for Analytics Engineers

## Joining datasets

A JOIN combines two relations by matching a join condition, often a key equality. An INNER JOIN includes only matched pairs, so customers without any orders do not appear in the inner-join result. A LEFT JOIN keeps every row from the left table and fills unmatched right-side columns with NULL. This distinction matters for retention analysis because excluding customers with zero orders would bias the count of inactive customers. Check the cardinality of both join keys before combining tables: joining two non-unique keys can multiply rows. For example, an account can have multiple devices and multiple payments, causing a many-to-many join to expand counts unintentionally. Validate the output row count and uniqueness assumptions.

## Filtering and aggregation

GROUP BY produces one group for each distinct combination of its grouping expressions. Aggregate functions such as SUM, COUNT, AVG, MIN, and MAX then compute values within those groups. WHERE filters input rows before grouping, whereas HAVING filters aggregated groups after GROUP BY. For example, to find users who placed more than three paid orders, first filter eligible orders in WHERE, group by customer_id, and use HAVING COUNT(*) > 3. COUNT(*) counts input rows, while COUNT(column) skips NULL values in that column. DISTINCT is not a substitute for fixing unintended row multiplication after a join; understand the grain of each table before aggregating. When joining order lines to payments, aggregate to the correct order level before joining if the grains differ.

## Indexes and query plans

Database indexes make certain searches faster by maintaining an auxiliary access structure. A B-tree index speeds selective lookups but adds write overhead because inserts and updates maintain the index. Index usefulness depends on data distribution and whether a query can efficiently apply its predicates. Query planners may prefer a sequential scan if a predicate selects most rows. Inspect EXPLAIN output rather than assuming an index guarantees improved latency. A compound index can help when filtering by its leading columns, but the leftmost-prefix behavior varies by database and plan. Measure both read performance and ongoing write cost before adding many indexes.

## Transactions and consistency

A transaction groups operations that should succeed or fail together. An ACID transaction has atomicity, consistency, isolation, and durability properties. Atomicity means that the entire transaction commits or rolls back. Isolation governs interactions between simultaneous transactions, and different isolation levels permit or prevent particular anomalies. Durability means committed changes survive certain failures according to the database's durability guarantees. A business operation that transfers funds should update the source and destination balances as one transaction, rather than committing only one side. Transaction correctness also requires suitable constraints and error handling.

## Window functions

A window function can calculate values across related rows while preserving individual output rows. ROW_NUMBER assigns a sequential integer to rows inside each partition according to ORDER BY. For example, partitioning by customer_id and ordering by event_timestamp descending identifies the newest event as row number one. To keep the latest event per customer, order by event_timestamp descending within each customer_id partition and retain ROW_NUMBER = 1. Add a deterministic tie breaker when two events have the same timestamp; without one, the chosen event may vary. LAG and LEAD access values from other rows inside the partition. Window frames control which rows participate in aggregate window functions such as running totals.

## Safe application queries

Applications should not concatenate untrusted input into SQL text. Parameterized SQL binds user-supplied values separately from the query text to reduce SQL injection risk. Database drivers handle values with bound parameters, preventing user-entered text from being interpreted as part of the SQL structure. Parameter binding does not automatically make dynamic column names or table names safe; identifiers should come from an allowlist. Use least-privilege database credentials and log query failures without recording secrets. Avoid allowing clients to submit arbitrary SQL with elevated permissions.
