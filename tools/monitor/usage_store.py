#!/usr/bin/env python3
"""Persistent SQLite usage tracker for StrixFold Dashboard (hourly/daily/weekly/monthly).

Uses Python standard library `sqlite3` (zero pip deps).
Safely tracks cumulative Prometheus counters across LLM restarts and dashboard restarts
without double-counting via per-run_dir checkpoints.
"""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "strixfold-monitor" / "usage.db"


class UsageStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS hourly_usage (
                    hour_key TEXT PRIMARY KEY,          -- 'YYYY-MM-DD HH:00' (local time)
                    day_key TEXT NOT NULL,              -- 'YYYY-MM-DD'
                    week_key TEXT NOT NULL,             -- 'YYYY-Www' (ISO week)
                    month_key TEXT NOT NULL,            -- 'YYYY-MM'
                    requests INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    gen_tokens INTEGER NOT NULL DEFAULT 0,
                    mtp_accepted INTEGER NOT NULL DEFAULT 0,
                    mtp_drafted INTEGER NOT NULL DEFAULT 0,
                    decode_seconds REAL NOT NULL DEFAULT 0.0,
                    prefill_seconds REAL NOT NULL DEFAULT 0.0,
                    peak_decode_tps REAL NOT NULL DEFAULT 0.0,
                    peak_prefill_tps REAL NOT NULL DEFAULT 0.0,
                    energy_wh REAL NOT NULL DEFAULT 0.0,
                    samples INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL DEFAULT 0.0
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_hourly_day ON hourly_usage(day_key);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_hourly_week ON hourly_usage(week_key);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_hourly_month ON hourly_usage(month_key);")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS session_checkpoints (
                    run_id TEXT PRIMARY KEY,
                    requests INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    gen_tokens INTEGER NOT NULL DEFAULT 0,
                    mtp_accepted INTEGER NOT NULL DEFAULT 0,
                    mtp_drafted INTEGER NOT NULL DEFAULT 0,
                    decode_seconds REAL NOT NULL DEFAULT 0.0,
                    prefill_seconds REAL NOT NULL DEFAULT 0.0,
                    updated_at REAL NOT NULL DEFAULT 0.0
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _time_keys(ts: float) -> tuple[str, str, str, str]:
        t = dt.datetime.fromtimestamp(ts)
        iso = t.isocalendar()
        hour_key = t.strftime("%Y-%m-%d %H:00")
        day_key = t.strftime("%Y-%m-%d")
        week_key = f"{iso.year}-W{iso.week:02d}"
        month_key = t.strftime("%Y-%m")
        return hour_key, day_key, week_key, month_key

    def record_tick(
        self,
        *,
        ts: float,
        dt_s: float,
        run_id: str,
        requests: int,
        prompt_tokens: int,
        gen_tokens: int,
        mtp_accepted: int,
        mtp_drafted: int,
        decode_seconds: float,
        prefill_seconds: float,
        live_decode_tps: float,
        live_prefill_tps: float,
        total_power_w: float,
    ) -> None:
        """Record counter deltas & energy for the current hour bucket cleanly."""
        hour_key, day_key, week_key, month_key = self._time_keys(ts)
        d_req = d_ptok = d_gtok = d_acc = d_dra = 0
        d_dec = d_pre = 0.0
        clamped_dt = max(0.0, min(30.0, float(dt_s)))
        energy_wh = max(0.0, float(total_power_w)) * clamped_dt / 3600.0

        with self._lock:
            cur = self._conn.cursor()
            if run_id:
                row = cur.execute(
                    "SELECT * FROM session_checkpoints WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if row is None:
                    # First time seeing this run_dir: seed its current counters ONCE
                    d_req = max(0, int(requests))
                    d_ptok = max(0, int(prompt_tokens))
                    d_gtok = max(0, int(gen_tokens))
                    d_acc = max(0, int(mtp_accepted))
                    d_dra = max(0, int(mtp_drafted))
                    d_dec = max(0.0, float(decode_seconds))
                    d_pre = max(0.0, float(prefill_seconds))
                else:
                    def delta_int(cur_v: int, prev_v: int) -> int:
                        return (cur_v - prev_v) if cur_v >= prev_v else cur_v

                    def delta_flt(cur_v: float, prev_v: float) -> float:
                        return (cur_v - prev_v) if cur_v >= prev_v else cur_v

                    d_req = delta_int(int(requests), int(row["requests"]))
                    d_ptok = delta_int(int(prompt_tokens), int(row["prompt_tokens"]))
                    d_gtok = delta_int(int(gen_tokens), int(row["gen_tokens"]))
                    d_acc = delta_int(int(mtp_accepted), int(row["mtp_accepted"]))
                    d_dra = delta_int(int(mtp_drafted), int(row["mtp_drafted"]))
                    d_dec = delta_flt(float(decode_seconds), float(row["decode_seconds"]))
                    d_pre = delta_flt(float(prefill_seconds), float(row["prefill_seconds"]))

                cur.execute(
                    """
                    INSERT INTO session_checkpoints
                        (run_id, requests, prompt_tokens, gen_tokens, mtp_accepted, mtp_drafted, decode_seconds, prefill_seconds, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        requests=excluded.requests,
                        prompt_tokens=excluded.prompt_tokens,
                        gen_tokens=excluded.gen_tokens,
                        mtp_accepted=excluded.mtp_accepted,
                        mtp_drafted=excluded.mtp_drafted,
                        decode_seconds=excluded.decode_seconds,
                        prefill_seconds=excluded.prefill_seconds,
                        updated_at=excluded.updated_at
                    """,
                    (run_id, int(requests), int(prompt_tokens), int(gen_tokens),
                     int(mtp_accepted), int(mtp_drafted), float(decode_seconds), float(prefill_seconds), ts),
                )

            cur.execute(
                """
                INSERT INTO hourly_usage
                    (hour_key, day_key, week_key, month_key, requests, prompt_tokens, gen_tokens,
                     mtp_accepted, mtp_drafted, decode_seconds, prefill_seconds,
                     peak_decode_tps, peak_prefill_tps, energy_wh, samples, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(hour_key) DO UPDATE SET
                    requests = requests + excluded.requests,
                    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                    gen_tokens = gen_tokens + excluded.gen_tokens,
                    mtp_accepted = mtp_accepted + excluded.mtp_accepted,
                    mtp_drafted = mtp_drafted + excluded.mtp_drafted,
                    decode_seconds = decode_seconds + excluded.decode_seconds,
                    prefill_seconds = prefill_seconds + excluded.prefill_seconds,
                    peak_decode_tps = MAX(peak_decode_tps, excluded.peak_decode_tps),
                    peak_prefill_tps = MAX(peak_prefill_tps, excluded.peak_prefill_tps),
                    energy_wh = energy_wh + excluded.energy_wh,
                    samples = samples + 1,
                    updated_at = excluded.updated_at
                """,
                (
                    hour_key, day_key, week_key, month_key,
                    d_req, d_ptok, d_gtok, d_acc, d_dra, d_dec, d_pre,
                    float(live_decode_tps), float(live_prefill_tps),
                    energy_wh, ts,
                ),
            )
            self._conn.commit()

    def _format_rows(self, rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            ptok = int(r["prompt_tokens"] or 0)
            gtok = int(r["gen_tokens"] or 0)
            acc = int(r["mtp_accepted"] or 0)
            dra = int(r["mtp_drafted"] or 0)
            dec_s = float(r["decode_seconds"] or 0.0)
            pre_s = float(r["prefill_seconds"] or 0.0)
            wh = float(r["energy_wh"] or 0.0)
            out.append({
                "period": str(r["period"]),
                "requests": int(r["requests"] or 0),
                "prompt_tokens": ptok,
                "gen_tokens": gtok,
                "total_tokens": ptok + gtok,
                "avg_decode_tps": round(gtok / dec_s, 1) if dec_s > 0 else 0.0,
                "avg_prefill_tps": round(ptok / pre_s, 1) if pre_s > 0 else 0.0,
                "peak_decode_tps": round(float(r["peak_decode_tps"] or 0.0), 1),
                "peak_prefill_tps": round(float(r["peak_prefill_tps"] or 0.0), 1),
                "mtp_accept_pct": round(100.0 * acc / dra, 1) if dra > 0 else 0.0,
                "energy_kwh": round(wh / 1000.0, 3),
            })
        return out

    def query_usage(self, granularity: str = "daily", limit: int | None = None) -> dict[str, Any]:
        g = granularity.lower().strip()
        col_map = {
            "hourly": ("hour_key", 24),
            "daily": ("day_key", 30),
            "weekly": ("week_key", 12),
            "monthly": ("month_key", 12),
        }
        col, default_lim = col_map.get(g, ("day_key", 30))
        lim = max(1, min(366, int(limit or default_lim)))

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    {col} AS period,
                    SUM(requests) AS requests,
                    SUM(prompt_tokens) AS prompt_tokens,
                    SUM(gen_tokens) AS gen_tokens,
                    SUM(mtp_accepted) AS mtp_accepted,
                    SUM(mtp_drafted) AS mtp_drafted,
                    SUM(decode_seconds) AS decode_seconds,
                    SUM(prefill_seconds) AS prefill_seconds,
                    MAX(peak_decode_tps) AS peak_decode_tps,
                    MAX(peak_prefill_tps) AS peak_prefill_tps,
                    SUM(energy_wh) AS energy_wh
                FROM hourly_usage
                GROUP BY {col}
                ORDER BY {col} DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()

            # Also compute quick today / this_week / this_month / all_time summary cards
            _, today_k, week_k, month_k = self._time_keys(time.time())

            def sum_where(where_sql: str, params: tuple[Any, ...]) -> dict[str, Any]:
                r = self._conn.execute(
                    f"""
                    SELECT
                        COALESCE(SUM(requests), 0) AS requests,
                        COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                        COALESCE(SUM(gen_tokens), 0) AS gen_tokens,
                        COALESCE(SUM(mtp_accepted), 0) AS mtp_accepted,
                        COALESCE(SUM(mtp_drafted), 0) AS mtp_drafted,
                        COALESCE(SUM(decode_seconds), 0.0) AS decode_seconds,
                        COALESCE(SUM(prefill_seconds), 0.0) AS prefill_seconds,
                        COALESCE(MAX(peak_decode_tps), 0.0) AS peak_decode_tps,
                        COALESCE(SUM(energy_wh), 0.0) AS energy_wh
                    FROM hourly_usage
                    {where_sql}
                    """,
                    params,
                ).fetchone()
                ptok, gtok = int(r["prompt_tokens"]), int(r["gen_tokens"])
                acc, dra = int(r["mtp_accepted"]), int(r["mtp_drafted"])
                dec_s, pre_s = float(r["decode_seconds"]), float(r["prefill_seconds"])
                return {
                    "requests": int(r["requests"]),
                    "prompt_tokens": ptok,
                    "gen_tokens": gtok,
                    "total_tokens": ptok + gtok,
                    "avg_decode_tps": round(gtok / dec_s, 1) if dec_s > 0 else 0.0,
                    "avg_prefill_tps": round(ptok / pre_s, 1) if pre_s > 0 else 0.0,
                    "peak_decode_tps": round(float(r["peak_decode_tps"]), 1),
                    "mtp_accept_pct": round(100.0 * acc / dra, 1) if dra > 0 else 0.0,
                    "energy_kwh": round(float(r["energy_wh"]) / 1000.0, 3),
                }

            summary = {
                "today": sum_where("WHERE day_key = ?", (today_k,)),
                "this_week": sum_where("WHERE week_key = ?", (week_k,)),
                "this_month": sum_where("WHERE month_key = ?", (month_k,)),
                "all_time": sum_where("", ()),
            }

        formatted = self._format_rows(list(reversed(rows)))
        return {
            "granularity": g if g in col_map else "daily",
            "db_path": str(self.db_path),
            "summary": summary,
            "buckets": formatted,
        }
