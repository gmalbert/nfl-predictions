# Native React application

The production application in `web/` uses React, JavaScript, and browser WebAssembly. Neither the build nor the deployed application imports Streamlit, runs Python, loads Pyodide, or translates Python UI calls. Existing Python ingestion and analysis tools elsewhere in the repository remain independent pipeline/reference tools.

## Implementation

- `web/src/native/home.jsx`: schedule, predictions, edges, betting reports/logs, game links, model metrics, feature searches, RSS/CSV/PDF reports, and session results.
- `historical.jsx`: full/sample historical play loading, all category/range/preset filters, pagination, and export.
- `props.jsx`, `props-model.js`: six player-prop views, player statistics, DraftKings calculator, native JSON tree inference, and parlay selection/correlation/export.
- `performance.jsx`: saved/fresh weekly grading, confidence and prop groups, trends, and ROI.
- `feature-engineering.js`: chronological game features and targets.
- `training.worker.js`, `training-math.js`: native XGBoost/LightGBM, stratified splits/folds, isotonic calibration, thresholds, feature importances, signals/returns, and Monte Carlo searches.
- `web/scripts/stage-data.mjs`: Node asset packaging and chunked play-by-play preparation. Generated builds exclude executable Python files and its former runtime assets.

## Validation

- Production Vite build succeeds.
- Native inference compared with all 28 existing player-prop models: maximum probability difference `6.84e-8` from Python XGBoost.
- Accuracy and ROI calculations match Python on 108 matched week-18 player predictions.
- Feature engineering matches all fields on 16 synthetic chronology/missing-value fixtures and 200 real games.
- Random-state splitting, fold allocation, and sampling match 20 Python fixtures.
- 2,400 isotonic predictions match sklearn within `1.1e-16`.
- Calibrated XGBoost training matches Python probabilities within `3.52e-8` and gain importances within `6.3e-8` on a 160-row fixture.
- Complete generation, including both native model engines and the 100-iteration spread search, completes in the installed Edge browser.
- Browser checks cover all five pages, nine prediction tabs, six player tabs, DraftKings calculation, parlay caps/correlations/export, 292,670 historical plays, filtering/export, performance modes, deep links, and 390px mobile layout.

LightGBM ran successfully in the browser; a Python LightGBM numerical comparison was unavailable because that package is absent from the local Python environment. Numerical model equality is assessed within floating-point tolerances, rather than byte-identical output. Visual checks and workflow checks do not prove every possible combination of filters and user inputs.

## Build and hosting

Use Node 22.12+ and a checkout with hydrated Git LFS data:

```sh
npm --prefix web ci
npm --prefix web run build
```

Deploy `web/dist` as static Cloudflare assets. Rebuild and redeploy to publish changed shared data. Browser actions retain generated/session results locally; they do not write to a server.
