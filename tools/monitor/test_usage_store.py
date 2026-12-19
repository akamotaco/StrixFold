#!/usr/bin/env python3
"""Unit tests for UsageStore (zero-dep SQLite persistent usage history)."""
from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

from usage_store import UsageStore


class TestUsageStore(unittest.TestCase):
    def test_seed_no_double_count_and_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "usage.db"
            t0 = dt.datetime.now().replace(minute=10, second=0, microsecond=0).timestamp()

            s1 = UsageStore(db)
            # 1. Seed existing session counters once
            s1.record_tick(
                ts=t0,
                dt_s=2.0,
                run_id="/tmp/run-A",
                requests=10,
                prompt_tokens=10000,
                gen_tokens=2000,
                mtp_accepted=500,
                mtp_drafted=600,
                decode_seconds=50.0,
                prefill_seconds=20.0,
                live_decode_tps=48.5,
                live_prefill_tps=520.0,
                total_power_w=180.0,  # 180W * 2s / 3600 = 0.1 Wh
            )
            s1.close()

            # 2. Re-open DB (simulates dashboard restart) with identical run_id & counters -> MUST NOT double count
            s2 = UsageStore(db)
            s2.record_tick(
                ts=t0 + 2.0,
                dt_s=2.0,
                run_id="/tmp/run-A",
                requests=10,
                prompt_tokens=10000,
                gen_tokens=2000,
                mtp_accepted=500,
                mtp_drafted=600,
                decode_seconds=50.0,
                prefill_seconds=20.0,
                live_decode_tps=42.0,
                live_prefill_tps=0.0,
                total_power_w=180.0,
            )
            res = s2.query_usage("hourly", limit=10)
            self.assertEqual(len(res["buckets"]), 10)
            b = res["buckets"][-1]
            self.assertEqual(b["requests"], 10)
            self.assertEqual(b["prompt_tokens"], 10000)
            self.assertEqual(b["gen_tokens"], 2000)
            self.assertEqual(b["total_tokens"], 12000)
            self.assertEqual(b["peak_decode_tps"], 48.5)
            self.assertEqual(b["avg_decode_tps"], 40.0)
            self.assertEqual(b["avg_prefill_tps"], 500.0)
            self.assertEqual(b["mtp_accept_pct"], 83.3)

            # 3. Subsequent incremental tick on same run_id adds exact deltas
            s2.record_tick(
                ts=t0 + 4.0,
                dt_s=2.0,
                run_id="/tmp/run-A",
                requests=13,
                prompt_tokens=12500,
                gen_tokens=2600,
                mtp_accepted=650,
                mtp_drafted=800,
                decode_seconds=65.0,
                prefill_seconds=25.0,
                live_decode_tps=51.2,
                live_prefill_tps=610.0,
                total_power_w=240.0,
            )
            b = s2.query_usage("hourly", limit=10)["buckets"][-1]
            self.assertEqual(b["requests"], 13)
            self.assertEqual(b["prompt_tokens"], 12500)
            self.assertEqual(b["gen_tokens"], 2600)
            self.assertEqual(b["peak_decode_tps"], 51.2)
            self.assertEqual(b["peak_prefill_tps"], 610.0)

            # 4. New run_id (LLM restarted; counters start small) adds on top of previous totals
            s2.record_tick(
                ts=t0 + 10.0,
                dt_s=2.0,
                run_id="/tmp/run-B",
                requests=2,
                prompt_tokens=1500,
                gen_tokens=400,
                mtp_accepted=100,
                mtp_drafted=120,
                decode_seconds=10.0,
                prefill_seconds=5.0,
                live_decode_tps=49.0,
                live_prefill_tps=300.0,
                total_power_w=200.0,
            )
            b = s2.query_usage("hourly", limit=10)["buckets"][-1]
            self.assertEqual(b["requests"], 15)
            self.assertEqual(b["prompt_tokens"], 14000)
            self.assertEqual(b["gen_tokens"], 3000)
            self.assertEqual(b["total_tokens"], 17000)

            # 5. Idle tick (run_id="") adds energy without changing token/request counts
            s2.record_tick(
                ts=t0 + 12.0,
                dt_s=30.0,
                run_id="",
                requests=0,
                prompt_tokens=0,
                gen_tokens=0,
                mtp_accepted=0,
                mtp_drafted=0,
                decode_seconds=0.0,
                prefill_seconds=0.0,
                live_decode_tps=0.0,
                live_prefill_tps=0.0,
                total_power_w=60.0,  # 60W * 30s / 3600 = 0.5 Wh
            )
            b = s2.query_usage("hourly", limit=10)["buckets"][-1]
            self.assertEqual(b["requests"], 15)
            self.assertEqual(b["gen_tokens"], 3000)
            self.assertGreater(b["energy_kwh"], 0.0)
            s2.close()

    def test_multi_period_aggregations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "usage.db"
            s = UsageStore(db)
            now = dt.datetime.now().replace(minute=30, second=0, microsecond=0)
            pts = [
                (now - dt.timedelta(days=45), "/tmp/r1", 5, 5000, 1000, 20.0, 10.0, 45.0, 1800.0),
                (now - dt.timedelta(days=10), "/tmp/r2", 8, 8000, 1600, 32.0, 16.0, 47.0, 3600.0),
                (now - dt.timedelta(hours=2), "/tmp/r3", 4, 4000, 800, 16.0, 8.0, 49.0, 1800.0),
                (now, "/tmp/r4", 6, 6000, 1200, 24.0, 12.0, 52.0, 1800.0),
            ]
            for ts_dt, rid, req, pt, gt, ds, ps, pk, pwr in pts:
                s.record_tick(
                    ts=ts_dt.timestamp(),
                    dt_s=20.0,
                    run_id=rid,
                    requests=req,
                    prompt_tokens=pt,
                    gen_tokens=gt,
                    mtp_accepted=gt // 2,
                    mtp_drafted=gt,
                    decode_seconds=ds,
                    prefill_seconds=ps,
                    live_decode_tps=pk,
                    live_prefill_tps=500.0,
                    total_power_w=pwr,
                )

            daily = s.query_usage("daily", limit=60)
            self.assertGreaterEqual(len(daily["buckets"]), 3)
            # Chronological ascending order
            periods = [b["period"] for b in daily["buckets"]]
            self.assertEqual(periods, sorted(periods))
            self.assertEqual(daily["summary"]["all_time"]["requests"], 23)
            self.assertEqual(daily["summary"]["all_time"]["gen_tokens"], 4600)
            self.assertEqual(daily["summary"]["all_time"]["prompt_tokens"], 23000)
            self.assertEqual(daily["summary"]["all_time"]["peak_decode_tps"], 52.0)

            weekly = s.query_usage("weekly", limit=12)
            self.assertGreaterEqual(len(weekly["buckets"]), 2)
            self.assertEqual(sum(b["requests"] for b in weekly["buckets"]), 23)

            monthly = s.query_usage("monthly", limit=12)
            self.assertGreaterEqual(len(monthly["buckets"]), 2)
            self.assertEqual(sum(b["gen_tokens"] for b in monthly["buckets"]), 4600)

            hourly = s.query_usage("hourly", limit=24)
            self.assertEqual(len(hourly["buckets"]), 24)
            # Only the 2 points within the last 24h (4 + 6 = 10 requests) appear in the 24h window
            self.assertEqual(sum(b["requests"] for b in hourly["buckets"]), 10)
            self.assertEqual(hourly["timezone"], "Asia/Seoul")
            s.close()

    def test_recent_requests_seed_timestamp_and_prune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "usage.db"
            # 09:30:15 UTC == 18:30:15 KST (Asia/Seoul)
            t0 = dt.datetime(2026, 12, 19, 9, 30, 15, tzinfo=dt.timezone.utc).timestamp()

            s1 = UsageStore(db, tz_name="Asia/Seoul")
            # 1. Initial seed marks pre-existing log entries as completed_at=None ("이전 기록")
            n = s1.record_requests(
                [
                    {"req_id": "chatcmpl-old1", "id": "old1", "prompt": 100, "cached": 0, "tokens": 20, "finish": "stop", "rounds": 4, "accepted": 15, "drafted": 20, "acc_pct": 75.0, "thinking": True},
                    {"req_id": "chatcmpl-old2", "id": "old2", "prompt": 200, "cached": 50, "tokens": 40, "finish": "stop", "rounds": 8, "accepted": 30, "drafted": 40, "acc_pct": 75.0, "thinking": False},
                ],
                ts=t0,
                is_initial_seed=True,
                max_keep=15,
            )
            self.assertEqual(n, 2)
            # Re-sending identical items is a zero-write no-op
            self.assertEqual(
                s1.record_requests([{"req_id": "chatcmpl-old2", "id": "old2"}], ts=t0 + 5, is_initial_seed=False),
                0,
            )

            # 2. Live completion gets exact detection timestamp
            n2 = s1.record_requests(
                [
                    {"req_id": "chatcmpl-old2", "id": "old2"},
                    {"req_id": "chatcmpl-live1", "id": "live1", "prompt": 500, "cached": 256, "tokens": 80, "finish": "stop", "rounds": 12, "accepted": 60, "drafted": 75, "acc_pct": 80.0, "thinking": True},
                ],
                ts=t0 + 10.0,
                is_initial_seed=False,
                max_keep=15,
            )
            self.assertEqual(n2, 1)
            rows = s1.query_recent_requests(limit=50)
            self.assertEqual([r["req_id"] for r in rows], ["chatcmpl-live1", "chatcmpl-old2", "chatcmpl-old1"])
            self.assertEqual(rows[0]["completed_str"], "12-19 18:30:25")
            self.assertIsNone(rows[1]["completed_at"])
            self.assertEqual(rows[1]["completed_str"], "이전 기록")
            s1.close()

            # 3. Re-opening DB (dashboard restart) preserves existing timestamp even on initial_seed=True
            s2 = UsageStore(db, tz_name="Asia/Seoul")
            self.assertEqual(
                s2.record_requests([{"req_id": "chatcmpl-live1", "id": "live1"}], ts=t0 + 100.0, is_initial_seed=True, max_keep=15),
                0,
            )
            rows2 = s2.query_recent_requests(limit=50)
            self.assertEqual(rows2[0]["completed_str"], "12-19 18:30:25")

            # 4. Rolling prune strictly caps stored rows at max_keep
            batch = [{"req_id": f"chatcmpl-b{i}", "id": f"b{i}", "prompt": 10, "tokens": 5} for i in range(25)]
            s2.record_requests(batch, ts=t0 + 200.0, is_initial_seed=False, max_keep=15)
            rows3 = s2.query_recent_requests(limit=100)
            self.assertEqual(len(rows3), 15)
            self.assertEqual(rows3[0]["req_id"], "chatcmpl-b24")
            self.assertEqual(rows3[-1]["req_id"], "chatcmpl-b10")
            s2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
