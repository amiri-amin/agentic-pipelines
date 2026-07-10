"""Create a small demo SQLite database (customers, products, orders)."""

from __future__ import annotations

import argparse
from pathlib import Path

from sqlalchemy import create_engine, text


def seed(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS orders"))
        conn.execute(text("DROP TABLE IF EXISTS products"))
        conn.execute(text("DROP TABLE IF EXISTS customers"))
        conn.execute(
            text("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT)")
        )
        conn.execute(text("CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL)"))
        conn.execute(
            text(
                "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, "
                "product_id INTEGER, quantity INTEGER, amount REAL)"
            )
        )
        customers = [
            (1, "Ada Lovelace", "UK"),
            (2, "Alan Turing", "UK"),
            (3, "Grace Hopper", "US"),
            (4, "Katherine Johnson", "US"),
        ]
        products = [(1, "RoboArm X1", 12999.0), (2, "Battery Pack", 799.0), (3, "Gripper", 349.0)]
        orders = [
            (1, 1, 1, 1, 12999.0),
            (2, 1, 2, 2, 1598.0),
            (3, 2, 3, 4, 1396.0),
            (4, 3, 1, 1, 12999.0),
            (5, 3, 3, 2, 698.0),
            (6, 4, 2, 1, 799.0),
        ]
        conn.execute(
            text("INSERT INTO customers VALUES (:a,:b,:c)"),
            [{"a": a, "b": b, "c": c} for a, b, c in customers],
        )
        conn.execute(
            text("INSERT INTO products VALUES (:a,:b,:c)"),
            [{"a": a, "b": b, "c": c} for a, b, c in products],
        )
        conn.execute(
            text("INSERT INTO orders VALUES (:a,:b,:c,:d,:e)"),
            [{"a": a, "b": b, "c": c, "d": d, "e": e} for a, b, c, d, e in orders],
        )
    print(f"Seeded demo database at {db_path} (4 customers, 3 products, 6 orders).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/demo.db")
    args = parser.parse_args()
    seed(args.db_path)


if __name__ == "__main__":
    main()
