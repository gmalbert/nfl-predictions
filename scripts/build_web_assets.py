"""Stage the public files consumed by the React dashboard."""

import csv
import gzip
import hashlib
import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_files"
PUBLIC = ROOT / "web/public/static"
FILES = PUBLIC / "files"
ASSET_LIMIT = 25 * 1024 * 1024
PLAY_COLUMNS = (
    "season", "week", "game_date", "game_id", "play_id", "season_type", "home_team", "away_team",
    "posteam", "defteam", "game_seconds_remaining", "qtr", "down", "ydstogo", "yardline_100",
    "play_type", "yards_gained", "desc", "epa", "wp", "posteam_score", "defteam_score",
    "score_differential", "pass_attempt", "rush_attempt", "complete_pass", "interception",
    "fumble_lost", "td_prob", "touchdown", "field_goal_result",
)
ACTUALS = {
    "passing": {"passing_yards": "passing_yards", "pass_tds": "passing_tds",
                "completions": "completions", "attempts": "attempts"},
    "rushing": {"rushing_yards": "rushing_yards", "rush_tds": "rushing_tds"},
    "receiving": {"receiving_yards": "receiving_yards", "rec_tds": "receiving_tds",
                  "receptions": "receptions"},
}
RUNTIME_PACKAGES = ("pandas", "scikit-learn", "xgboost", "lightgbm", "pillow", "requests", "jinja2", "packaging", "narwhals", "tzdata")
EXTRA_WHEELS = {"plotly": "6.9.0", "reportlab": "5.0.1"}


def publish(source, relative=None):
    relative = relative or source.relative_to(ROOT).as_posix()
    target = FILES / relative
    if source.stat().st_size > ASSET_LIMIT:
        raise ValueError(f"{relative} exceeds the Cloudflare asset size limit")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_mtime_ns != source.stat().st_mtime_ns:
        shutil.copy2(source, target)
    return relative


def play_by_play():
    source = DATA / "nfl_play_by_play_historical.csv.gz"
    if not source.is_file() or source.stat().st_size < 200:
        raise ValueError("The play-by-play archive is missing. Run git lfs pull before building.")
    out = PUBLIC / "plays"
    out.mkdir(parents=True, exist_ok=True)
    signature = [source.stat().st_size, source.stat().st_mtime_ns, Path(__file__).stat().st_mtime_ns]
    index = out / "index.json"
    if index.exists():
        previous = json.loads(index.read_text(encoding="utf-8"))
        if previous["signature"] == signature and all((out / name).exists() for name in previous["files"]):
            return previous["files"]

    files = []
    sample = defaultdict(list)
    counts = defaultdict(int)
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.reader(input_file, delimiter="\t")
        header = next(reader)
        columns = [name for name in PLAY_COLUMNS if name in header]
        indexes = [header.index(name) for name in columns]
        season_index = header.index("season")
        output_file = None
        try:
            for index_number, row in enumerate(reader):
                if index_number % 50_000 == 0:
                    if output_file is not None:
                        output_file.close()
                    name = f"plays-{len(files):02}.dat"
                    files.append(name)
                    output_file = gzip.open(out / name, "wt", compresslevel=4, encoding="utf-8", newline="")
                    writer = csv.writer(output_file, delimiter="\t")
                    writer.writerow(columns)
                season = int(row[season_index])
                values = [row[column] for column in indexes]
                counts[season] += 1
                if len(sample[season]) < 200:
                    sample[season].append(values)
                writer.writerow(values)
        finally:
            if output_file is not None:
                output_file.close()
    if not files:
        raise ValueError("The play-by-play archive contains no rows")
    for name in files:
        if (out / name).stat().st_size > ASSET_LIMIT:
            raise ValueError(f"{name} exceeds the Cloudflare asset size limit")
    for stale in out.iterdir():
        if stale.name not in files and stale.name not in ("index.json", "sample.dat") and stale.is_file():
            stale.unlink()
    sample_path = out / "sample.dat"
    with gzip.open(sample_path, "wt", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file, delimiter="\t")
        writer.writerow(columns)
        writer.writerows(sample[max(sample)])
    (out / "index.json").write_text(json.dumps({"files": files, "signature": signature, "rows": sum(counts.values())}), encoding="utf-8")
    return files


def weekly_actuals():
    rows = {}
    for group, fields in ACTUALS.items():
        with (DATA / f"player_{group}_stats.csv").open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                key = (row["season"], row["week"], row["player_name"].strip())
                if not all(key):
                    continue
                target = rows.setdefault(key, defaultdict(float))
                for input_name, output_name in fields.items():
                    if row[input_name]:
                        target[output_name] += float(row[input_name])
    filename = "data_files/weekly_actuals.csv"
    fields = ["season", "week", "player_name", *(name for group in ACTUALS.values() for name in group.values())]
    with (FILES / filename).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for (season, week, name), stats in sorted(rows.items()):
            writer.writerow({"season": season, "week": week, "player_name": name, **{field: stats[field] for field in fields[3:]}})
    return filename


def publish_feed():
    relative = "data_files/alerts_feed.xml"
    site = urlsplit(os.environ.get("PUBLIC_SITE_URL", ""))
    if site.geturl() and (site.scheme not in ("http", "https") or not site.netloc or site.path not in ("", "/") or site.query or site.fragment):
        raise ValueError("PUBLIC_SITE_URL must be the origin of the dashboard")
    rss = ElementTree.parse(ROOT / relative)
    channel = rss.getroot().find("channel")
    channel.find("link").text = urlunsplit((site.scheme, site.netloc, "/", "", ""))
    for link in channel.findall("item/link"):
        query = urlsplit(link.text or "").query
        link.text = urlunsplit((site.scheme, site.netloc, "/", query, ""))
    rss.write(FILES / relative, encoding="utf-8", xml_declaration=True)
    return relative


def browser_runtime():
    installed = ROOT / "web/node_modules/pyodide"
    runtime = PUBLIC / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    core = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
    for name in core:
        shutil.copy2(installed / name, runtime / name)
    lock = json.loads((installed / "pyodide-lock.json").read_text(encoding="utf-8"))
    version = json.loads((installed / "package.json").read_text(encoding="utf-8"))["version"]
    cdn = f"https://cdn.jsdelivr.net/pyodide/v{version}/full"
    assets = {}

    def include(package):
        asset = lock["packages"][package]
        name = asset["file_name"]
        if name not in assets:
            assets[name] = (f"{cdn}/{name}", asset["sha256"])
            for dependency in asset["depends"]:
                include(dependency)

    for package in RUNTIME_PACKAGES:
        include(package)

    def fetch(name, url, digest):
        destination = runtime / name
        if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == digest:
            return
        with urlopen(url, timeout=60) as response:
            content = response.read(ASSET_LIMIT + 1)
        if len(content) > ASSET_LIMIT or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Invalid browser runtime asset: {name}")
        destination.write_bytes(content)

    wheel_index = runtime / "extras.json"
    if wheel_index.exists():
        previous = json.loads(wheel_index.read_text(encoding="utf-8"))
    else:
        previous = {}
    extras = {}
    for package, version in EXTRA_WHEELS.items():
        wheel = previous.get(package)
        if wheel is None or wheel["version"] != version:
            with urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30) as response:
                release = json.load(response)
            entry = next(asset for asset in release["urls"] if asset["filename"].endswith("none-any.whl"))
            wheel = {"version": version, "name": entry["filename"], "url": entry["url"], "sha256": entry["digests"]["sha256"]}
        assets[wheel["name"]] = (wheel["url"], wheel["sha256"])
        extras[package] = wheel

    with ThreadPoolExecutor(max_workers=8) as executor:
        downloads = [executor.submit(fetch, name, *source) for name, source in assets.items()]
        for download in downloads:
            download.result()
    wheel_index.write_text(json.dumps(extras), encoding="utf-8")
    for stale in runtime.iterdir():
        if stale.is_file() and stale.name not in (*core, wheel_index.name) and stale.name not in assets:
            stale.unlink()
    return {"wheels": [entry["name"] for entry in extras.values()]}


def build():
    source_files = (
        "predictions.py", "footer.py", "nfl-gather-data.py", "player_props/__init__.py",
        "player_props/backtest.py", "scripts/generate_rss.py",
    )
    common = [publish(ROOT / name) for name in source_files]
    common.extend(publish(source) for source in sorted((ROOT / "pages").glob("[1-4]_*.py")))
    common.extend(publish(source, source.name) for source in sorted((ROOT / "web/python").glob("*.py")))
    home = [
        "nfl_games_historical_with_predictions.csv", "nfl_games_historical.csv",
        "betting_recommendations_log.csv", "model_metrics.json", "model_feature_importances.csv",
        "monte_carlo_results.json", "best_features_spread.txt", "best_features_moneyline.txt",
        "best_features_totals.txt", "gridiron-oracle-transparent.png", "favicon.ico",
        "csv_icon.png", "pdf_icon.png", "best_bets_today.json",
    ]
    home = [publish(DATA / name) for name in home]
    home.append(publish_feed())
    home.extend(publish(source) for pattern in ("nfl_schedule_*.csv", "logos/*.png") for source in sorted(DATA.glob(pattern)))
    props = [publish(DATA / name) for name in ("players.csv", "player_props_predictions.csv")]
    props.extend(publish(source) for source in sorted(DATA.glob("player_*_stats.csv")))
    models = [publish(source) for source in sorted((ROOT / "player_props/models").glob("*.json"))]
    performance = [props[1], weekly_actuals()]
    performance.extend(publish(source) for pattern in ("accuracy_results_week*.json", "player_props_predictions_week*.csv") for source in sorted(DATA.glob(pattern)))
    prediction_file = DATA / "nfl_games_historical_with_predictions.csv"
    manifest = {
        "common": common,
        "home": home,
        "historical": [home[0]],
        "props": props + models + [name for name in home if "/nfl_schedule_" in name],
        "parlay": props[:2],
        "performance": performance,
        "plays": play_by_play(),
        "predictionsModified": prediction_file.stat().st_mtime,
        "runtime": browser_runtime(),
    }
    (PUBLIC / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    build()
