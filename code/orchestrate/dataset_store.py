"""Read-only relational access across the 8 challenge SQLite databases, CSVs, and campaign briefs."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any


def _ro_connect(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Dataset SQLite DB not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


class DatasetStore:
    """Thread/async-safe read-only facade over dataset/*.sqlite, campaign_briefs/, and CSV inputs."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.briefs_by_campaign = self._load_campaign_briefs()

    def _load_campaign_briefs(self) -> dict[str, dict[str, str]]:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        mapping: dict[str, dict[str, str]] = {}
        if not briefs_dir.exists():
            return mapping
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = re.search(r"Campaign ID\*\*?\s*`?(campaign_\d+)`?", text, re.I)
            if m:
                cid = m.group(1)
                first_line = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else md_path.stem
                mapping[cid] = {
                    "campaign_id": cid,
                    "brief_file": md_path.name,
                    "title": first_line,
                    "content": text,
                }
        return mapping

    def load_requests(self, csv_path: Path | None = None) -> list[dict[str, str]]:
        target = csv_path or (self.dataset_dir / "marketing_requests.csv")
        with target.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def get_request_row(self, case_id: str, csv_path: Path | None = None) -> dict[str, str]:
        for row in self.load_requests(csv_path):
            if row["case_id"] == case_id:
                return row
        raise KeyError(f"case_id '{case_id}' not found in {csv_path or self.dataset_dir}")

    def get_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        return self.briefs_by_campaign.get(
            campaign_id,
            {
                "campaign_id": campaign_id,
                "brief_file": "",
                "title": campaign_id,
                "content": "",
            },
        )

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        with _ro_connect(self.dataset_dir / "case_scopes.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_deliveries_for_scopes(
        self, scope_ids: list[str], as_of: str
    ) -> tuple[list[dict[str, Any]], int]:
        if not scope_ids:
            return [], 0
        placeholders = ",".join("?" for _ in scope_ids)
        with _ro_connect(self.dataset_dir / "delivery_report.sqlite") as conn_dr, _ro_connect(
            self.dataset_dir / "ads.sqlite"
        ) as conn_ad:
            post_cnt = conn_dr.execute(
                f"SELECT COUNT(*) FROM delivery_report WHERE scope_id IN ({placeholders}) AND delivery_date > ?",
                [*scope_ids, as_of],
            ).fetchone()[0]

            rows = conn_dr.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
                ORDER BY scope_id, delivery_id
                """,
                [*scope_ids, as_of],
            ).fetchall()

            ad_ids = sorted({r["ad_id"] for r in rows})
            ad_map: dict[str, dict[str, Any]] = {}
            if ad_ids:
                ad_ph = ",".join("?" for _ in ad_ids)
                for ar in conn_ad.execute(
                    f"SELECT * FROM ads WHERE ad_id IN ({ad_ph})", ad_ids
                ).fetchall():
                    ad_map[ar["ad_id"]] = dict(ar)

            results: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                ad_info = ad_map.get(d["ad_id"], {})
                d["ad_source"] = ad_info.get("ad_source", "campaign")
                d["brand"] = ad_info.get("brand", "")
                d["ad_copy"] = ad_info.get("ad_copy", "")
                d["cta"] = ad_info.get("cta", "")
                d["media_path"] = ad_info.get("media_path", "")
                results.append(d)
            return results, int(post_cnt)

    def get_delivery_by_id(self, delivery_id: str) -> dict[str, Any] | None:
        with _ro_connect(self.dataset_dir / "delivery_report.sqlite") as conn_dr, _ro_connect(
            self.dataset_dir / "case_scopes.sqlite"
        ) as conn_sc, _ro_connect(self.dataset_dir / "ads.sqlite") as conn_ad:
            row = conn_dr.execute(
                "SELECT * FROM delivery_report WHERE delivery_id = ?", (delivery_id,)
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            sc = conn_sc.execute(
                "SELECT * FROM case_scopes WHERE scope_id = ?", (d["scope_id"],)
            ).fetchone()
            ad = conn_ad.execute(
                "SELECT * FROM ads WHERE ad_id = ?", (d["ad_id"],)
            ).fetchone()
            d["scope"] = dict(sc) if sc else None
            d["ad"] = dict(ad) if ad else None
            return d

    def get_ad_limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        with _ro_connect(self.dataset_dir / "ad_limits.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({placeholders})
                  AND effective_on <= ?
                  AND reported_on <= ?
                ORDER BY limit_id
                """,
                [*scope_ids, as_of, as_of],
            ).fetchall()
            return [dict(r) for r in rows]

    def get_outcome_reports(self, delivery_ids: list[str]) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with _ro_connect(self.dataset_dir / "outcome_reports.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM outcome_reports
                WHERE delivery_id IN ({placeholders})
                ORDER BY reported_on ASC, report_id ASC
                """,
                delivery_ids,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_secondary_reports(self, delivery_ids: list[str]) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with _ro_connect(self.dataset_dir / "secondary_reports.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM secondary_reports
                WHERE delivery_id IN ({placeholders})
                ORDER BY reported_on ASC, report_id ASC
                """,
                delivery_ids,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        with _ro_connect(self.dataset_dir / "ads.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_peer_deliveries(
        self, campaign_id: str, as_of: str
    ) -> list[dict[str, Any]]:
        peer_ads = [
            a for a in self.get_campaign_ads(campaign_id) if a.get("ad_source") == "peer"
        ]
        if not peer_ads:
            return []
        peer_ids = [a["ad_id"] for a in peer_ads]
        ph = ",".join("?" for _ in peer_ids)
        with _ro_connect(self.dataset_dir / "delivery_report.sqlite") as conn_dr:
            dels = [
                dict(r)
                for r in conn_dr.execute(
                    f"""
                    SELECT * FROM delivery_report
                    WHERE ad_id IN ({ph}) AND delivery_date <= ?
                    ORDER BY delivery_id
                    """,
                    [*peer_ids, as_of],
                ).fetchall()
            ]
        del_ids = [d["delivery_id"] for d in dels]
        outs = [o for o in self.get_outcome_reports(del_ids) if o["reported_on"] <= as_of]
        secs = [s for s in self.get_secondary_reports(del_ids) if s["reported_on"] <= as_of]
        out_by_d: dict[str, list[dict[str, Any]]] = {}
        for o in outs:
            out_by_d.setdefault(o["delivery_id"], []).append(o)
        sec_by_d: dict[str, list[dict[str, Any]]] = {}
        for s in secs:
            sec_by_d.setdefault(s["delivery_id"], []).append(s)
        for d in dels:
            d["outcomes"] = out_by_d.get(d["delivery_id"], [])
            d["secondaries"] = sec_by_d.get(d["delivery_id"], [])
        return dels

    def get_ab_tests(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with _ro_connect(self.dataset_dir / "ab_tests.sqlite") as conn:
            comp_rows = conn.execute(
                f"""
                SELECT DISTINCT comparison_id FROM ab_tests
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                """,
                [*delivery_ids, as_of],
            ).fetchall()
            comp_ids = [r["comparison_id"] for r in comp_rows]
            if not comp_ids:
                return []
            c_ph = ",".join("?" for _ in comp_ids)
            rows = conn.execute(
                f"""
                SELECT * FROM ab_tests
                WHERE comparison_id IN ({c_ph}) AND reported_on <= ?
                ORDER BY comparison_id, arm_id
                """,
                [*comp_ids, as_of],
            ).fetchall()
            return [dict(r) for r in rows]

    def get_video_segments(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        with _ro_connect(self.dataset_dir / "video_segment_metrics.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms ASC
                """,
                [*delivery_ids, as_of],
            ).fetchall()
            return [dict(r) for r in rows]
