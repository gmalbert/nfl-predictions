"""Run the analytics and downloads inside the browser's Python worker."""

import json
import os
import runpy
import traceback
from pathlib import Path

import pandas as pd

from dashboard_ui import Rerun, Stop, install


UI = install()
ROOT = Path.cwd()
DATA = ROOT / "data_files"
PAGES = {
    "historical": "pages/1_Historical_Data.py",
    "props": "pages/2_Player_Props.py",
    "parlay": "pages/3_Parlay_Builder.py",
    "performance": "pages/4_Model_Performance.py",
}
RESEARCH_NOTICE = (
    "Research-only predictions: legacy probabilities, confidence tiers, and historical returns "
    "are not promotion evidence. No bankroll sizing or live-bet recommendation is enabled "
    "until the V2 shadow period passes its documented calibration, CLV, ROI, and sample-size gates."
)
SCRIPTS = {}


def script(filename):
    if filename not in SCRIPTS:
        source = ROOT / filename
        SCRIPTS[filename] = compile(source.read_bytes(), str(source), "exec")
    namespace = {"__file__": str(ROOT / filename), "__name__": "__main__"}
    exec(SCRIPTS[filename], namespace)
    return namespace


def render(page, query_json, origin, event_json):
    query = json.loads(query_json)
    event = json.loads(event_json)
    if event.get("id", "").startswith("home:button:🔄 Refresh Data:"):
        UI.cache_data.clear()
        event = {}
    for _ in range(4):
        UI.begin(page, query, origin, event)
        try:
            if page == "home":
                home = script("predictions.py")
                home["_background_load"]()
                home["home_page"]()
            else:
                UI.warning(RESEARCH_NOTICE)
                script(PAGES[page])
        except Rerun:
            event = {}
            continue
        except Stop:
            pass
        except Exception as error:
            traceback.print_exc()
            UI.error(f"Could not render the dashboard: {error}")
        break
    return UI.result()


def browser_plays(sample=False):
    folder = ROOT / "plays"
    files = [folder / "sample.tsv.gz"] if sample else sorted(folder.glob("plays-*.tsv.gz"))
    if not files:
        raise FileNotFoundError("Could not load the play-by-play archive")
    frames = [pd.read_csv(file, sep="\t", dtype={"epa": "float32", "wp": "float32"}) for file in files]
    df = frames[0] if sample else pd.concat(frames, ignore_index=True)
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    return df


def rss_download():
    from scripts import generate_rss

    generate_rss.SITE_URL = f"{UI.origin}/"
    generate_rss.ALERTS_ITEM_PATH = "/"
    if generate_rss.generate_feed() == 0:
        UI.success("RSS feed rebuilt successfully.")
        UI.download_button("Download RSS Feed", (DATA / "alerts_feed.xml").read_bytes(),
                           file_name="alerts_feed.xml", mime="application/rss+xml")
    else:
        UI.error("The RSS feed could not be rebuilt.")


def train_predictions():
    if UI.session_state.get("_training_confirmed"):
        return False
    UI.session_state["_training_confirmed"] = True
    names = ("nfl_games_historical_with_predictions.csv", "model_metrics.json", "model_feature_importances.csv",
             "best_features_spread.txt")
    snapshots = {file: (file.read_bytes(), file.stat()) if file.exists() else None for file in (DATA / name for name in names)}
    try:
        runpy.run_path(str(ROOT / "nfl-gather-data.py"), run_name="__main__")
    except Exception as error:
        for file, original in snapshots.items():
            if original is None:
                file.unlink(missing_ok=True)
            else:
                contents, stat = original
                file.write_bytes(contents)
                os.utime(file, (stat.st_atime, stat.st_mtime))
        traceback.print_exc()
        UI.error(f"Prediction generation failed: {error}")
        UI.session_state.pop("_training_confirmed", None)
        return False
    UI.cache_data.clear()
    UI.success("Predictions generated for this browser session.")
    return True


def grade_completed_games():
    log_path = DATA / "betting_recommendations_log.csv"
    if not log_path.exists():
        return
    history = pd.read_csv(DATA / "nfl_games_historical.csv", sep="\t").set_index("game_id")
    log = pd.read_csv(log_path)
    changed = False
    played_dates = pd.to_datetime(log["gameday"], errors="coerce").lt(pd.Timestamp.today().normalize())
    pending = log[log["bet_result"].eq("pending") & log["game_id"].isin(history.index) & played_dates]
    for index, bet in pending.iterrows():
        home_score, away_score = history.loc[bet["game_id"], ["home_score", "away_score"]]
        if pd.isna(home_score) or pd.isna(away_score) or bet["recommended_team"] not in (bet["home_team"], bet["away_team"]):
            continue
        margin = home_score - away_score
        if bet["recommended_team"] == bet["away_team"]:
            margin = -margin
        if bet["bet_type"] == "spread" and pd.notna(bet["spread_line"]):
            margin += abs(bet["spread_line"])
            odds = -110
        elif bet["bet_type"] == "moneyline_underdog" and pd.notna(bet["moneyline_odds"]) and bet["moneyline_odds"]:
            odds = bet["moneyline_odds"]
        else:
            continue
        stake = 100  # The legacy performance report measures profit on a $100 flat stake.
        profit = (stake * odds / 100 if odds > 0 else stake * 100 / abs(odds)) if margin > 0 else -stake if margin < 0 else 0
        log.loc[index, ["actual_home_score", "actual_away_score", "bet_result", "bet_profit"]] = [
            home_score, away_score, "win" if margin > 0 else "loss" if margin < 0 else "push", profit,
        ]
        changed = True
    if changed:
        ending = log_path.with_suffix(".tmp")
        log.to_csv(ending, index=False)
        os.replace(ending, log_path)
