"""Durable, idempotent prediction journal storage.

DATABASE_URL enables persistent PostgreSQL storage (recommended for Streamlit
Cloud). Without it, the app uses local SQLite and clearly labels that storage
as ephemeral across rebuilds/redeploys.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import Column, Float, Integer, MetaData, String, Table, Text, create_engine, inspect, select, update

PREDICTION_COLUMNS = [
    "id", "created_utc", "market", "slug", "horizon", "window_start",
    "window_end", "price_to_beat", "reference_latest", "closing_average",
    "reference_side", "reference_status", "technical_score", "technical_side",
    "seconds_left", "official_outcome", "engine_scores", "notes",
]


class JournalStore:
    def __init__(self, database_url: str | None = None, sqlite_path: str | None = None):
        url = database_url or os.getenv("DATABASE_URL")
        if url:
            if url.startswith("postgres://"):
                url = "postgresql+psycopg://" + url[len("postgres://"):]
            elif url.startswith("postgresql://"):
                url = "postgresql+psycopg://" + url[len("postgresql://"):]
            self.engine = create_engine(url, pool_pre_ping=True, pool_recycle=1800)
            self.persistent = True
            self.backend = "PostgreSQL"
        else:
            path = sqlite_path or os.path.join(os.path.dirname(__file__), "prediction_journal.sqlite")
            self.engine = create_engine(
                "sqlite:///" + os.path.abspath(path),
                connect_args={"check_same_thread": False, "timeout": 20},
            )
            self.persistent = False
            self.backend = "local SQLite · may reset on redeploy"

        self.metadata = MetaData()
        self.predictions = Table(
            "predictions", self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("created_utc", String, nullable=False),
            Column("market", String), Column("slug", String), Column("horizon", String),
            Column("window_start", String), Column("window_end", String),
            Column("price_to_beat", Float), Column("reference_latest", Float),
            Column("closing_average", Float), Column("reference_side", String),
            Column("reference_status", String), Column("technical_score", Float),
            Column("technical_side", String), Column("seconds_left", Float),
            Column("official_outcome", String), Column("notes", Text),
            Column("engine_scores", Text),
        )
        self.auto_keys = Table(
            "automatic_prediction_keys", self.metadata,
            Column("contract_key", String, primary_key=True),
            Column("prediction_id", Integer, nullable=False),
            Column("created_utc", String, nullable=False),
        )
        self.metadata.create_all(self.engine)
        self._migrate_legacy_schema()

    def _migrate_legacy_schema(self) -> None:
        existing = {c["name"] for c in inspect(self.engine).get_columns("predictions")}
        with self.engine.begin() as conn:
            if "engine_scores" not in existing:
                conn.exec_driver_sql("ALTER TABLE predictions ADD COLUMN engine_scores TEXT")
            if "notes" not in existing:
                conn.exec_driver_sql("ALTER TABLE predictions ADD COLUMN notes TEXT")
        self.metadata = MetaData()
        self.predictions = Table("predictions", self.metadata, autoload_with=self.engine)
        self.auto_keys = Table("automatic_prediction_keys", self.metadata, autoload_with=self.engine)

    def rows(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            result = conn.execute(select(self.predictions).order_by(self.predictions.c.id.desc()))
            records = [dict(row._mapping) for row in result]
        frame = pd.DataFrame(records)
        for column in PREDICTION_COLUMNS:
            if column not in frame.columns:
                frame[column] = None
        return frame[PREDICTION_COLUMNS]

    def save(self, record: dict[str, Any]) -> int:
        values = {k: record.get(k) for k in PREDICTION_COLUMNS if k != "id"}
        with self.engine.begin() as conn:
            result = conn.execute(self.predictions.insert().values(**values))
            return int(result.inserted_primary_key[0])

    def save_automatic(self, record: dict[str, Any]) -> str:
        """Insert once per contract, then refresh that same row on later polls."""
        slug = str(record.get("slug") or "")
        window_end = str(record.get("window_end") or "")
        if not slug or not window_end:
            raise ValueError("Automatic journal records require slug and window_end")
        key = slug + "|" + window_end
        values = {k: record.get(k) for k in PREDICTION_COLUMNS if k not in ("id", "official_outcome")}
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(self.auto_keys.c.prediction_id).where(self.auto_keys.c.contract_key == key)
            ).first()
            if existing:
                prediction_id = int(existing[0])
                conn.execute(
                    update(self.predictions).where(self.predictions.c.id == prediction_id).values(**values)
                )
                return "updated"
            result = conn.execute(self.predictions.insert().values(**values))
            prediction_id = int(result.inserted_primary_key[0])
            conn.execute(self.auto_keys.insert().values(
                contract_key=key, prediction_id=prediction_id,
                created_utc=datetime.now(timezone.utc).isoformat(),
            ))
            return "created"

    def save_official_outcome(self, row_id: int, outcome: str) -> None:
        if outcome not in ("UP", "DOWN"):
            raise ValueError("Official outcome must be UP or DOWN")
        with self.engine.begin() as conn:
            conn.execute(
                update(self.predictions).where(self.predictions.c.id == int(row_id))
                .values(official_outcome=outcome)
            )


def closing_window_stats(rows: list[dict[str, Any]], start_ts: int, end_ts: int) -> dict[str, Any]:
    """Return unique observed one-second candles and explicit missing seconds.

    Missing seconds are never interpolated or silently treated as observations.
    Duplicate timestamps are collapsed to one candle.
    """
    expected = set(range(int(start_ts), int(end_ts)))
    unique = {}
    for row in rows:
        try:
            ts = int(row["timestamp"])
            price = float(row["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if ts in expected:
            unique[ts] = {"timestamp": ts, "close": price}
    ordered = [unique[ts] for ts in sorted(unique)]
    missing = sorted(expected.difference(unique))
    return {
        "rows": ordered,
        "received": len(ordered),
        "expected": len(expected),
        "missing_seconds": missing,
        "coverage_pct": (len(ordered) / len(expected) * 100) if expected else 0.0,
    }
