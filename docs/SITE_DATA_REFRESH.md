# Recurring Site refresh

The private review Site carries its refresh engine in `maintenance/`, so unattended runs need no local checkout, browser session, Python installation, or stored credentials. Sites source credentials are acquired afresh for the selected Site through its connector.

From the selected Site source checkout, install the locked engine dependencies and run:

```sh
npm --prefix maintenance/web ci --ignore-scripts
node maintenance/web/scripts/refresh-site-snapshot.mjs
```

The writer retrieves the public nflverse game dataset, updates the current-season schedule/results, regenerates calibrated model predictions, checks coverage and probability bounds, and updates the static snapshot and manifest timestamp. A failed fetch, training step, or validation leaves the published snapshot intact. It does not change app design, code, permissions, or player-prop inputs.

After a successful write, package/push and publish the selected Site using the Sites source workflow. This publication is required because the review Site intentionally serves static assets with no backend. Confirm a terminal successful deployment. On failure, retain the last successful release and report the failure; never report success based only on a saved schedule or a local data write.

The linked cloud task runs daily at 6:00 AM America/New_York. Before changing or creating a schedule, inspect the Site's existing automations to avoid duplicates. Retry failed source/deployment access with fresh connector credentials, without storing tokens or changing Site access.
