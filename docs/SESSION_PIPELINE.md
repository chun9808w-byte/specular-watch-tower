# In-memory sessions and browser overlays

The dashboard keeps verified lab sessions in a bounded Python dictionary. Normal face processing reads the enrolled gallery, current permissions, and active sessions from RAM. It does not query SQL for each face or track. Redis and Kafka are not required.

## Session lifetime and attendance

With the default **15-minute TTL**, a verified person remains in the session cache after their face disappears. A permitted sighting refreshes `last_seen`, including sightings from another camera or a newly linked track. Missing frames, camera stops, and temporary occlusion do not immediately log the person out.

The default mode keeps completed session summaries separate from entries. First verification atomically saves an active session and one ENTERED event to data/sessions.sqlite3. Sightings use the RAM cache, with heartbeat writes at most once per second and no per-frame session SELECT. TTL expiry atomically finalizes a summary and a retryable outbox record for the existing history writer.

TTL expiry means no accepted sighting within the configured window, not a confirmed physical exit. Camera stops and track ID changes retain the session until TTL; clean application shutdown finalizes it with end_reason shutdown. After a crash, unexpired active rows and ENTERED records recover without duplicate entry logs. Face embeddings are never persisted and a new track still needs fresh face verification. A crash can lose roughly one heartbeat interval plus worker scheduling delay.

Existing daily attendance records remain available in Attendance. Daily attendance + session summaries additionally records once per day. ENTERED events are durable in either enabled session record mode. Completed summaries contain exit_time (last verified sighting), duration_seconds and end_reason.

## Session deduplication and the Audit Log

Open **Audit Log** (`#sessions`) to see active in-memory entries above completed, saved summaries. Each active row includes the stable session ID, first and last sighting, remaining inactivity TTL, and **Duplicate entries suppressed**. Repeated verified track entries for the same identity reuse its existing session, even when ByteTrack assigns a new body ID or another camera sees that person. The duplicate count measures suppressed entry events; it does not count physical exits or returns.

For a five-second re-entry demonstration:

1. Start the camera and let an enrolled person become recognized and permitted. Find their single active row in **Audit Log** and note its session ID.
2. Have that person leave the frame for five seconds and return, facing the camera if a new body track needs verification.
3. After verification, the same row and session ID remain, `last_seen` advances, and its inactivity window refreshes. If this creates a new verified track entry, **Duplicate entries suppressed** increases. If ByteTrack retained the existing body track, no new entry was attempted and the count may stay unchanged.
4. The saved ENTERED ledger appears immediately in Audit Log. A distinct completed summary appears after TTL expiry or clean application shutdown. Reentry within TTL refreshes the existing active session without another ENTERED row.

The default TTL is 900 seconds (15 minutes), configurable in **Performance**. A five-second gap stays in the same session only when it is shorter than the configured inactivity TTL. Restarting the application clears this in-memory protection; saved completed history remains. Disabling live session matching also disables session-entry deduplication.

## Recognition and session identity

In **Body-Master mode**, ByteTrack owns body IDs. Unverified bodies receive cropped face detection and gallery verification; a threshold match locks the body identity. Recognized, permitted bodies then confirm or refresh the identity's session. Session deduplication is keyed by the recognized identity, rather than by a transient body ID. A returning person assigned a new body ID must be verified again before that ID can reuse the active session. Locked bodies keep refreshing their session while visible without running face recognition again.

### Legacy face-only two-tier recognition

The optional face-only pipeline supports the following cache-first recognition path:

1. A brand-new visible track must first provide a crop that passes the existing face-quality and pose gate.
2. Its first accepted embedding is compared with the small set of eligible, unexpired session templates. The defaults require cosine similarity **at least 0.65** and a best/second-best margin **at least 0.12**. A model/gallery namespace, matching dimension, and current access permission must also agree.
3. A strong, unambiguous session hit immediately links the new track to that previously verified person. The new track reports **one actual sample** and `recognition_source: session`; it does not invent additional verification frames. Authorized-track locking then skips further ArcFace calls while that track stays visible.
4. A session miss follows the normal full-gallery verification process. Its default three consistent clean samples remain required for a new authorization. The full-gallery centroid matrix is cached between enrollment changes instead of being rebuilt for every lookup.

Only full verification can seed or replace a session's normalized EMA template. Session re-links refresh the heartbeat without feeding their new embedding back into the template. Ambiguous matches, expired sessions, revoked access, and incompatible models/gallery revisions cannot take the fast path. If authorized-track locking is disabled, the normal recognition path is used.

The default capacity is **4,096 active sessions**. Expired summaries have a separate bounded pending buffer. A full cache applies admission backpressure rather than evicting an active visit or fabricating an early departure. State diagnostics expose capacity rejections and summaries awaiting storage. Session embeddings are excluded from state responses, history, CSV, and notifications.

## Border deadzone

The pipeline rejects face boxes touching the inner **30-pixel camera border margin before ByteTrack**. Those boxes create no tracks and generate no recognition embeddings. This reduces clipped faces and repeated track creation near door-frame edges. A frame too small to contain an interior area yields no eligible faces.

This margin uses source-frame pixels and is separate from the recognition ROI and equipment polygons. Enrollment reference images do not receive this camera-border filter. Setting the margin to `0` removes the additional inset; boxes actually touching the image boundary are still excluded.

## Queues and video display

Camera incident events use bounded writer queues, and optional Telegram/webhook delivery uses its own worker. Session creation and finalization commit atomically to the session ledger; repeated sightings use bounded heartbeat writes. Pending completed-session outbox records survive crashes and retry until acknowledged. Storage failures remain visible and do not claim a successful saved entry.

Dashboard previews contain **unannotated JPEG pixels**. Face/body boxes, labels, and polygon coordinates travel as separate metadata attached to that exact preview response. The browser draws SVG overlays only after the corresponding image has loaded. Frame tokens, stream epochs, and request-generation checks discard obsolete results after navigation, stops, reconnects, or replacement frames.

Browsers do not receive native RTSP directly in this implementation. The backend still captures/decodes RTSP, resizes previews, and JPEG-encodes them; this change removes dashboard box/label painting from those image pixels. The CLI retains its annotated local debug preview.

## Configure and inspect

Open **Performance** for the session TTL, re-link threshold/margin, cache capacity, attendance write mode, and quality-gate edge margin. The seed YAML fields are:

```yaml
sessions:
  enabled: true
  ttl_seconds: 900
  max_sessions: 4096
  rejoin_threshold: 0.65
  rejoin_margin: 0.12
  record_mode: expiry_only  # or daily_and_sessions
quality:
  edge_margin_px: 30
```

Saved dashboard settings take precedence over seed YAML. Overview shows active sessions. Audit Log separates persisted ENTERED entries from completed session summaries and estimated exit/duration; entries survive reload or crash recovery. Search and day filtering apply to the corresponding saved records.

- `GET /api/sessions?q=...&day=YYYY-MM-DD` returns matching history and the active-cache snapshot.
- `GET /api/sessions.csv` exports up to the latest 10,000 committed summaries.
- `GET /api/cameras/{id}/frame.jpg` returns the raw preview JPEG with `X-Frame-Token` and `X-Frame-Metadata` for its overlay.

Session history is stored in `data/supervision.sqlite3` with the normal dashboard state path. Unknown-face and security incidents continue to enter the background storage/delivery queues immediately when their decision criteria are met; they do not wait for a 15-minute attendance timeout. See [Lab modules and Telegram setup](LAB_MODULES.md) for their evidence and notification controls.

Tests exercise TTL refresh/expiry with a fake clock, cross-camera identity deduplication, pending-summary retries, strict session matching and fallback, namespace/permission invalidation, truthful sample counts, cached-gallery invalidation, and border filtering before tracking. Frontend checks cover repeated rendering of the same active session, escaped labels, and enabled/disabled empty states. These checks do not establish recognition accuracy or a particular live-camera FPS.
