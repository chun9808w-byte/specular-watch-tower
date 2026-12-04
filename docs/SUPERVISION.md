# Track verification, attendance, and supervisor reviews

For student/staff profiles, class permissions, recent presence, security zones, Armed Mode, and Telegram delivery, see [Lab modules](LAB_MODULES.md).

The dashboard uses the existing SCRFD → ByteTrack → quality gate → ArcFace → normalized EMA pipeline. A verification state now belongs to each continuous visible face track. Cosine scores are similarities, not probabilities or proof that a person is permitted to enter a room.

| State | Default evidence | Behavior |
| --- | --- | --- |
| `PENDING` | Fewer than the required clean embeddings, ambiguous matching, or an empty gallery | Yellow label; no attendance or supervisor alert |
| `AUTHORIZED` | At least 3 clean embeddings, cosine ≥0.45, margin ≥0.08, and 2 consecutive qualifying matches | Green name; record attendance; stop ArcFace calls while this track remains continuously visible |
| `UNAUTHORIZED` | At least 5 consecutive clean failed EMA comparisons with gallery cosine <0.38 | Red unrecognized/review label; save face, person-context, and full-frame images and queue a supervisor review |

Initial recognition prioritizes brief appearances: `acquisition_every_n_frames: 1` takes the first accepted embeddings on consecutive processed frames. Candidate agreement counts from the first clean sample, so three consistent samples authorize on frames 1, 2, 3, rather than the old frames 1, 4, 7, 10. Rejected crops do not increase the count, and score/margin thresholds are unchanged. At 10 processed FPS, the three-frame evidence spans approximately 0.2 seconds after the first usable observation, excluding capture/queue delay; poor visibility can still delay a decision.

The fast burst is bounded to five accepted samples by default. After a decision or that budget, uncertain/unknown tracks use `every_n_frames: 3`; gray-zone faces do not cause unlimited per-frame recognition. Scores in the 0.38–0.45 gap and ambiguous close matches stay pending. `UNAUTHORIZED` tracks can recover when later samples match an enrolled student. An empty gallery remains pending.

Once authorized, the name stays locked and the display reads **Verified · tracking**. ArcFace is not called again while the track remains continuously visible. Lost/reassociated tracks require fresh evidence. SCRFD still detects faces on processed frames; this recognition-lock change does not remove detection cost.

Locks and accumulated evidence reset after a missed processed observation, reconnect, long capture stall, gallery replacement, or model/settings restart. Reappearing ByteTrack IDs receive new visible-continuity generations and must verify again. Track IDs can still be associated incorrectly, so alerts are review requests and this baseline does not operate a physical access-control system.

## Attendance

The default mode now writes an expiry-only session summary in **Lab sessions**; see [Session pipeline](SESSION_PIPELINE.md). **Attendance** retains historical daily records and CSV export. In the optional daily mode, one student receives one record per calendar day across all cameras, using **Asia/Kuala_Lumpur (UTC+08:00)**. A restart preserves records. The dashboard loads the latest 200 records; the CSV contains up to the latest 10,000. CSV fields beginning with spreadsheet formula characters are escaped.

Attendance and alert metadata live in `data/supervision.sqlite3` beside the dashboard state. A bounded 4,096-key daily-identity cache and pending reservations suppress repeat attendance before enqueue/INSERT. After restart, the first uncached identity/day requires one indexed read; an existing attendance row is not inserted again. Read-only page polling does not modify the database. Pending verification is displayed on the camera, not added to the activity record feed.

An asynchronous local writer commits records without performing network requests. Changing **Record attendance & review alerts** pauses both kinds of new records; existing records remain available.

## Unknown-person cooldown and crops

The cooldown compares normalized unknown EMA vectors across cameras using cosine ≥0.60 by default, scoped to the recognition model fingerprint and embedding dimension. It starts after a local alert commits and expires after 600 seconds. Repeated sightings do not keep extending the expiry. This is approximate similarity-based deduplication, not a guaranteed identity association.

Unknown vectors stay only in a bounded RAM cache, default 2,048 entries, and disappear on application restart. They are never returned by the API, included in CSV/webhook payloads, or written to the review database. A continuously visible track produces one review decision; a reappearing track may produce another after cooldown expiry.

New reviews save a **vertical person-context view**: a full-height strip centered horizontally on the detected face, at least a 9:16 portrait width or three face widths, shifted/clamped to the image edges. It includes the visible body below the face without adding a body-detection model. A body outside the source frame cannot be recovered; very large close-up faces or already narrow sources may use the full available width.

Context images are bounded to a maximum side of 960 pixels and 256 KiB. JPEGs remain atomic SQLite BLOBs, with at most 500 review image bundles retained for at most 7 days by default. New metadata uses `image_kind: "person_context"`; existing face-only JPEGs remain unchanged and display as **Face crop**. New images display vertically as **Person view** without cropping. The webhook sends the same context JPEG; recognition still uses aligned faces, not body pixels. Acknowledgment updates the local review and does not retract an already delivered webhook.

Queues and transient-pressure retries are bounded. The Alerts view reports worker/storage/delivery failures rather than treating a failed notification as successful. Decisions are durable after local commit. In-memory work that has not committed cannot survive an abrupt process kill.

## Configure supervisor delivery

Existing installations keep their selected destination. The example configuration now selects **Telegram + dashboard**; the webhook option below remains supported. Local reviews work without a webhook URL and show `not_configured`. To activate external delivery, stop the existing dashboard and start its server from PowerShell with the destination in its environment:

```powershell
$env:CHOKEPOINT_ALERT_WEBHOOK_URL = "https://your-receiver.example/reviews"
# Optional Bearer token, if your receiver requires one:
$env:CHOKEPOINT_ALERT_WEBHOOK_TOKEN = "your-token"
.\Start-GPU-Dashboard.cmd
```

Use your actual receiver address. The receiver must accept a generic JSON POST; an automation receiver can forward it to the supervisor's messaging service. A service-specific Slack/Discord/email payload adapter is not included. URLs and tokens stay in the server environment; Performance stores only the environment-variable names, and exports never contain their values.

Payloads contain the alert ID, capture time, camera, track, decision state, clean sample count, cosine score and threshold context, `type: "unknown_review"`, `identity_verified: false`, and a human-review label. When retained, the JPEG is included as `image_base64` with `image_content_type: "image/jpeg"`. No face embedding is sent. HTTPS destinations are supported; plain HTTP is restricted to loopback for local testing. Redirects are not followed.

A dedicated delivery worker reads the durable outbox. A slow or unavailable receiver does not block the local attendance writer or camera inference. Delivery has a three-attempt total budget, a 3-second request timeout, and short cancellable backoff. The attempt count survives restart; failed delivery preserves the local review. Disabling supervision pauses delivery, and selecting dashboard-only prevents further webhook attempts after any current request finishes. A server can accept a message just before a connection fails, so receivers should deduplicate using `alert_id`.

## Configuration and APIs

Recognition defaults are in `config.example.yaml`: `threshold`, `margin`, `ema_alpha`, `min_samples`, `confirm_matches`, `acquisition_every_n_frames`, `every_n_frames`, `unknown_min_samples`, `unknown_threshold`, and `lock_authorized`. Supervisor controls live under `app.supervision` in dashboard settings. Existing saved settings take precedence over seed YAML. Thresholds and cooldown similarity need evaluation on the intended scenes and enrolled population.

- `GET /api/attendance` and `GET /api/attendance.csv`
- `GET /api/alerts`
- `GET /api/alerts/{id}/image.jpg`
- `POST /api/alerts/{id}/acknowledge`

The same loopback/host/origin protections apply to these endpoints. Crop responses use `Cache-Control: no-store`. JSON record endpoints accept limits from 1 to 1,000. Only the dashboard worker creates attendance/review side effects; the CLI still writes observation JSONL, stripping internal EMA payloads.

Verification covers state transitions and recovery, compute skipping after authorization, loss/reassociation reset, grey-zone and empty-gallery behavior, global cooldown, persistence, KL midnight, bounded crops, queue pressure, failed storage, blocked webhook independence, retries/reconfiguration, acknowledgment, CSV escaping, and API/frontend integration. Model accuracy and live-camera throughput are separate evaluations. Skipping embeddings on authorized tracks saves recognition work; SCRFD still runs on every processed frame, so this does not establish 24 FPS per camera.
