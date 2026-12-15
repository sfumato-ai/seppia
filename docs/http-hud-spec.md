# HTTP HUD — behavioral spec

This document is the behavioral specification for issue #99: a browser-viewable,
zero-dependency dashboard served by `seppia serve` itself. It is derived from an
external Python prototype (`monitor-seppia.py` + `panel-seppia.html`, ~270 lines,
standard library only) that has been running on Windows with an RTX 4090.

The prototype is a *reference implementation*, not a dependency. The engine must
not spawn Python, call external binaries, or load a CDN at runtime.

## Goals

1. Make the existing `--hud` data reachable from another machine and after the
   fact. `--hud` stays exactly as it is (console-only).
2. Reuse the existing stats struct. No new sampling fields are invented.
3. Respect the single-binary / zero-Python design. The HTML page is compiled in
   at build time through `cmake/GenerateWebUI.cmake`, like `web/index.html`.

## Endpoints

All endpoints are additive. Existing routes are unchanged.

| Route | Method | Auth | Description |
| :--- | :--- | :--- | :--- |
| `/hud` | GET | none | Self-contained dashboard page (inline CSS/JS, no external requests). |
| `/v1/stats/history` | GET | `/v1/*` key on the main listener | Fixed-size ring of compact samples. |
| `/v1/stats/stream` | GET | `/v1/*` key on the main listener | SSE stream of full `/v1/stats` snapshots at 1 Hz. |
| `/v1/stats` | GET | `/v1/*` key | Unchanged. |

On a dedicated stats listener (`--stats-host` / `--stats-port`), `/hud`,
`/health`, `/v1/stats`, `/v1/stats/history` and `/v1/stats/stream` are
unauthenticated so the panel works when `--api-key` is set on the inference
listener. No completion routes are registered on the stats listener.

### `GET /v1/stats/history`

```json
{
  "capacity": 240,
  "interval_s": 1.0,
  "count": 137,
  "samples": [
    {
      "t": 1765312345000,
      "vram_used_bytes": 25232924672,
      "vram_total_bytes": 25756696576,
      "util_pct": 98,
      "power_w": 431.2,
      "temp_c": 68,
      "cpu_pct": 24.5,
      "ram_used_bytes": 41231686041,
      "ram_total_bytes": 137438953472,
      "decode_tok_s": 384.6,
      "prefill_tok_s": 0.0,
      "kv_used_tokens": 462391,
      "kv_max_tokens": 524288,
      "last_request": {
        "prompt_tokens": 42,
        "generated_tokens": 96,
        "ttft_s": 0.382,
        "spec_tokens_per_round": 3.18,
        "finish": "stop"
      }
    }
  ]
}
```

Samples are oldest first. The ring overwrites the oldest sample when full.
Missing telemetry values are `null`. The sampler starts with the server and
runs at 1 Hz even when no browser is connected — that is the whole point of
server-side retention.

### `GET /v1/stats/stream`

`Content-Type: text/event-stream`, one `data: <full /v1/stats JSON>` line per
second, `data: [DONE]` at the end. Query parameter `?n=<count>` limits the
number of emitted snapshots (default 0 = unlimited). A limited stream closes
by itself, which also makes it easy to test.

## Dashboard behavior

`/hud` polls `/v1/stats` at 1 Hz and loads `/v1/stats/history` once on start
and every 5 s. If `/v1/stats/stream` is reachable it can be used instead of
polling (the page exposes a Live toggle).

Rendered elements, matching the prototype:

- 4×2 metric cards with 120-point sparklines: VRAM, RAM, GPU util, power,
  temperature, CPU, decode tok/s, prefill tok/s.
- Context-fill ring from `kv.used_tokens / kv.max_tokens`.
- DFlash2 line: `spec_tokens_per_round` and accepted-token ratio.
- Recent-requests table (last 40 distinct `last_request` entries from the
  history ring): prompt tokens, generated tokens, TTFT, decode tok/s,
  spec tok/round, finish reason.
- Degraded-state message when telemetry is unavailable (e.g. no NVML on the
  build machine) instead of showing zeros as if they were measurements.

No external fonts, scripts, stylesheets, images or network calls.

## CLI surface

```
--stats-host ADDR   address for the dedicated panel listener (default: --host)
--stats-port PORT   port for the dedicated panel listener (default: 0 = same listener)
--stats-history N   ring capacity, 0..4096 (default: 240; 0 disables sampling)
```

`--stats-port 0` (the default) keeps the one-listener behavior, so existing
deployments are unaffected. When a separate port is set, the banner/log prints
both URLs.

## Non-goals

- No changes to `--hud` (console TTY panel) behavior.
- No new stats fields; the page is a second renderer over `stats_json()`.
- No Python sidecar, no build-time network access, no CDN.
- No authentication changes on the main listener.
