from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase

load_dotenv()

_driver: Driver | None = None

def get_driver() -> Driver:
    """Return the process-wide driver, opening it on first use."""
    global _driver
    if _driver is None:
        uri = os.getenv("NEO4J_URI")
        user = os.getenv("NEO4J_USER")
        password = os.getenv("NEO4J_PASSWORD")
        if not (uri and user and password):
            raise RuntimeError(
                "NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD must be set "
                "(copy .env_example to .env and fill them in)."
            )
        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            driver.verify_connectivity()
        except Exception as exc:  # surface a friendly hint, keep the cause
            driver.close()
            raise RuntimeError(
                f"Could not connect to Neo4j at {uri}. Is the database running "
                "(`docker-compose up -d neo4j`)?"
            ) from exc #exception chaining so the original error is preserved
        _driver = driver
    return _driver


def run_read(cypher: str, **params: Any) -> list[dict]:
    """Run a read query and return its records as a list of dicts."""
    with get_driver().session() as session:
        result = session.execute_read(lambda tx: list(tx.run(cypher, **params)))
    return [record.data() for record in result]


def run_write(cypher: str, **params: Any) -> None:
    """Run a single write query in an auto-committed write transaction."""
    with get_driver().session() as session:
        session.execute_write(lambda tx: tx.run(cypher, **params).consume())


def run_write_batch(cypher: str, rows: list[dict], batch_size: int = 5000) -> int:
    """Run a write query once per chunk of ``rows``, exposed to Cypher as ``$rows``."""
    total = 0
    with get_driver().session() as session:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            session.execute_write(lambda tx: tx.run(cypher, rows=chunk).consume())
            total += len(chunk)
    return total


def close_driver() -> None:
    """Close the driver if it was opened. Safe to call when it wasn't."""
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None