import os
from collections.abc import Iterator

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

_pool: ConnectionPool | None = None


def open_pool() -> None:
    """Called from the FastAPI lifespan. Fails fast if the database can't be reached."""
    global _pool
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set (put the Neon connection string in .env)")
    _pool = ConnectionPool(url, min_size=1, max_size=5, open=False,
                           kwargs={"row_factory": dict_row},
                           check=ConnectionPool.check_connection)
    _pool.open(wait=True, timeout=30)


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def get_conn() -> Iterator[Connection]:
    """FastAPI dependency: one pooled connection per request."""
    if _pool is None:
        raise RuntimeError("Database pool is not open")
    with _pool.connection() as conn:
        yield conn
