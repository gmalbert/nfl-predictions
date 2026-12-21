"""Publish a fail-closed NFL availability record for the Sports Picks Grid.

The legacy recommendation CSV is a Streamlit research journal, not a scheduled
feed of validated predictions and time-stamped market quotes. Do not promote
its rows. The approved v2 export path is not wired to production yet.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


SPORT = "NFL"
DATA_DIR = Path("data_files")
OUT_PATH = DATA_DIR / "best_bets_today.json"
LOG_PATH = DATA_DIR / "betting_recommendations_log.csv"
EASTERN = ZoneInfo("America/New_York")


def _write(today: date, season: int, status: str, reason: str, notes: str, **audit) -> None:
    payload = {
        "meta": {
            "sport": SPORT,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_version": None,
            "season": str(season),
            "game_date": today.isoformat(),
            "status": status,
            "empty_reason": reason,
            "notes": notes,
            "audit": audit,
        },
        "bets": [],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[{SPORT}] {status}: {notes}")


def _dates(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_datetime(frame[name], errors="coerce", format="mixed").dt.date


def main(*, today: date | None = None) -> None:
    today = today or datetime.now(EASTERN).date()
    season = today.year - int(today.month <= 2)
    if not (today.month >= 9 or today.month == 1 or (today.month == 2 and today.day <= 15)):
        _write(today, season, "no_picks", "offseason", "NFL off-season")
        return

    schedule_path = DATA_DIR / f"nfl_schedule_{season}.csv"
    try:
        schedule = pd.read_csv(schedule_path, usecols=["date", "home_team", "away_team"])
        if schedule.empty or schedule[["home_team", "away_team"]].isna().any().any():
            raise ValueError("Missing schedule rows or teams")
        schedule_dates = _dates(schedule, "date")
        if schedule_dates.isna().any():
            raise ValueError("Invalid schedule date")
    except (OSError, ValueError):
        _write(today, season, "pipeline_failed", "schedule_unavailable",
               f"Cannot verify the NFL slate: {schedule_path.name} is missing or invalid.")
        return

    scheduled_games = int((schedule_dates == today).sum())
    if scheduled_games == 0:
        if min(schedule_dates) <= today <= max(schedule_dates):
            _write(today, season, "no_picks", "no_scheduled_games",
                   f"No NFL games listed for {today}.", scheduled_games=0)
        else:
            _write(today, season, "pipeline_failed", "schedule_date_uncovered",
                   f"The NFL schedule does not cover {today}.")
        return

    try:
        log = pd.read_csv(LOG_PATH, usecols=["gameday", "season"])
        log_dates = _dates(log, "gameday")
    except (OSError, ValueError):
        _write(today, season, "pipeline_failed", "recommendation_source_unavailable",
               "Scheduled NFL games exist, but the research journal is missing or invalid.",
               scheduled_games=scheduled_games)
        return

    logged_today = int(((log_dates == today) & (pd.to_numeric(log["season"], errors="coerce") == season)).sum())
    valid_dates = log_dates.dropna()
    audit = {
        "scheduled_games": scheduled_games,
        "same_day_research_rows": logged_today,
        "latest_research_game_date": max(valid_dates).isoformat() if len(valid_dates) else None,
    }
    if logged_today == 0:
        _write(today, season, "pipeline_failed", "no_current_recommendation_input",
               f"Scheduled NFL games exist on {today}, but the legacy journal has no current-season rows for that date. "
               "No validated, timestamped production input is wired to this export.", **audit)
        return

    _write(today, season, "release_hold", "legacy_research_only",
           "Legacy NFL journal rows are research-only; public export requires a validated model and time-stamped quotes.",
           **audit)


if __name__ == "__main__":
    main()
