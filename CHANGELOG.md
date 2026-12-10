# Changelog

## v9.0.0 — 2026-12-10

Major release. The app now keeps itself on the newest web build even when the
phone is offline, and several long-standing freeze/layout bugs are fixed.

### Offline-latest (headline change)
- The newest OTA bundle is cached **inside the pinned manifest as data URLs**
  (JS + CSS source embedded), so the existing APK loader can import it with no
  network access.
- Offline launches no longer fall back to the old bundled APK code. After one
  online launch, the app can start the latest version with Wi-Fi/data off.
- The pin advances automatically when a newer version is published: a stale
  pin is cleared and the app reloads into the newest build. Manual rollback
  pins are therefore intentionally overridden by newer releases.
- A small `dcsudoku.latestMeta` record stores version/build/timestamp so the
  comparison stays correct even when CDN sources are briefly inconsistent.
- Upgrade note: no reinstall is required. The first online launch on v9 seeds
  the data-URL pin; every later launch is offline-capable.

### Stability
- Solver has a 120,000-node cap. Unsolvable or contradictory givens used to
  hang the UI (millions of nodes); they now return "no solution" quickly.
- The solver is skipped entirely while adding printed numbers — there is
  nothing to verify until Confirm.
- Saves are debounced/coalesced; corrupt or unwritable saved state is
  self-healed instead of freezing the app (the "clear app data fixes it" case).
- Undo history is capped at 60 snapshots.

### Layout / phone rendering
- Board now fills the screen width while keeping its height, so it never
  paints over the caption or controls below it.
- Native WebView content is kept clear of the status bar.
- OTA badge moved to the bottom edge so it no longer covers the action buttons.

### Prior fixes carried into v9
- v0.8.x: board ROI buffer for OCR (row-1 digits no longer chopped),
  delay-proof ingestion schedule (three morning IST slots + skip-if-published
  guard + rebase push), removal of the dead FastAPI backend service,
  17-given minimum for Confirm, and multiple OCR/vote repairs.
