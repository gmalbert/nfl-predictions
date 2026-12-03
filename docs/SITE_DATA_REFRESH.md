# Recurring Site refresh

The private review Site carries its refresh engine in `maintenance/`, so unattended runs need no local checkout, browser session, Python installation, or stored credentials. Sites source credentials are acquired afresh for the selected Site through its connector.

From the selected Site source checkout, install the locked engine dependencies and run:

```sh
npm --prefix maintenance/web ci --ignore-scripts
node maintenance/web/scripts/refresh-site-snapshot.mjs
```

The writer retrieves the public nflverse game dataset, updates the current-season schedule/results, regenerates calibrated model predictions, checks coverage and probability bounds, and updates the static snapshot and manifest timestamp. A failed fetch, training step, or validation leaves the published snapshot intact. It also refreshes current player statistics, player-prop inputs and recent play-by-play while preserving the app design and permissions. The current published GitHub Actions feature set is consumed rather than running Monte Carlo again.

After a successful write, package/push and publish the selected Site using the Sites source workflow. This publication is required because the review Site intentionally serves static assets with no backend. Confirm a terminal successful deployment. On failure, retain the last successful release and report the failure; never report success based only on a saved schedule or a local data write.

The linked cloud task runs daily at 6:00 AM America/New_York. Before changing or creating a schedule, inspect the Site's existing automations to avoid duplicates. Retry failed source/deployment access with fresh connector credentials, without storing tokens or changing Site access.

Feature selection runs in GitHub Actions weekly on Tuesdays at 09:00 UTC, after Monday games, with manual dispatch available. The dashboard displays the published results and exposes no feature-search execution controls. The daily Site task consumes those selected features and updates the current-season snapshot.
