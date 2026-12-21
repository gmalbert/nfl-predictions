import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from scripts import export_best_bets as exporter


class TestNFLExport(unittest.TestCase):
    def export(self, day, schedule, log):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            season = day.year - int(day.month <= 2)
            out = root / "best_bets_today.json"
            log_path = root / "betting_recommendations_log.csv"
            if schedule is not None:
                (root / f"nfl_schedule_{season}.csv").write_text(
                    "date,home_team,away_team\n" + schedule
                )
            if log is not None:
                log_path.write_text("gameday,season,confidence_tier\n" + log)
            with patch.multiple(exporter, DATA_DIR=root, OUT_PATH=out, LOG_PATH=log_path):
                exporter.main(today=day)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["bets"], [])
            return payload["meta"]

    def test_scheduled_game_with_only_stale_journal_is_not_a_quiet_board(self):
        meta = self.export(date(2026, 12, 21), "2026-12-21,KC,NE\n",
                           "2025-12-21,2025,Elite\n2026-01-04 00:00:00,2025,Good\n")
        self.assertEqual(meta["status"], "pipeline_failed")
        self.assertEqual(meta["empty_reason"], "no_current_recommendation_input")
        self.assertEqual(meta["audit"], {"scheduled_games": 1, "same_day_research_rows": 0,
                                        "latest_research_game_date": "2026-01-04"})

    def test_january_uses_the_prior_season(self):
        meta = self.export(date(2027, 1, 4), "2027-01-04,BUF,NE\n", "2027-01-04,2026,Elite\n")
        self.assertEqual(meta["season"], "2026")
        self.assertEqual(meta["status"], "release_hold")
        self.assertEqual(meta["empty_reason"], "legacy_research_only")
        self.assertEqual(meta["audit"]["same_day_research_rows"], 1)

    def test_genuine_off_day_does_not_need_legacy_journal(self):
        meta = self.export(date(2026, 12, 22), "2026-12-21,KC,NE\n2026-12-24,DAL,NYG\n", None)
        self.assertEqual(meta["status"], "no_picks")
        self.assertEqual(meta["empty_reason"], "no_scheduled_games")

    def test_missing_schedule_is_not_reported_as_no_games(self):
        meta = self.export(date(2026, 12, 21), None, None)
        self.assertEqual(meta["status"], "pipeline_failed")
        self.assertEqual(meta["empty_reason"], "schedule_unavailable")

    def test_schedule_ending_before_request_is_not_reported_as_no_games(self):
        meta = self.export(date(2026, 12, 21), "2026-12-20,KC,NE\n", None)
        self.assertEqual(meta["empty_reason"], "schedule_date_uncovered")

    def test_missing_journal_when_games_exist_is_distinct(self):
        meta = self.export(date(2026, 12, 21), "2026-12-21,KC,NE\n", None)
        self.assertEqual(meta["empty_reason"], "recommendation_source_unavailable")

    def test_offseason_does_not_require_sources(self):
        meta = self.export(date(2027, 3, 1), None, None)
        self.assertEqual(meta["status"], "no_picks")
        self.assertEqual(meta["empty_reason"], "offseason")
