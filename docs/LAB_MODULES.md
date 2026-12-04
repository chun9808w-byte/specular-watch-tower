# Lab registration, presence, security zones, and Telegram

The existing Vision Console design is retained. **People** manages registration and permissions, **Overview** shows recent presence, **Facility** controls security mode and zones, and **Alerts** provides incident search and evidence images.

## Register students and staff

Use **People → Enroll person** to enter an ID, name, role (**Student**, **TA**, or **Lecturer**), assigned lab session, and access permission. Capture or upload **3–5 reference images**: frontal, slight left/right, and a slight downward tilt. Keep angles modest so images pass the pose and sharpness gate. Enrollment does not certify that the supplied images represent distinct poses.

SCRFD finds five landmarks; alignment produces a 112×112 face for ArcFace ResNet-50 (`w600k_r50.onnx`). The accepted normalized 512-dimensional embeddings are averaged and normalized into a master vector. SQLite stores the master, original sum, count, and model fingerprint alongside profile metadata. Keeping the sum gives each accepted reference equal weight when adding more images later. Vectors are excluded from public profile responses.

Edit a person's details or revoke access without deleting their face enrollment. **Class/session access** revokes or restores everyone assigned to that session. An individual revocation still applies after a class is restored. **Facility → Active lab session** optionally permits only the matching assigned session; a blank value applies no session filter. Role alone does not override an access or session restriction. Profiles and class changes have a local registration audit trail.

Existing galleries receive default metadata using their previous identity as ID/name, role Student, and unrestricted session. Their embeddings are preserved. The internal gallery identity stays stable when display details change.

## Fast verification and records

The pipeline remains SCRFD-10GF → ByteTrack → pose/quality gate → ArcFace → normalized tracklet EMA. Default detector input is 640×640; saved Performance settings still control its actual size.

Green means a recognized identity with current lab permission. Yellow means verifying. Red means an unrecognized or access-denied decision requiring supervisor review. By default, three consistent accepted samples can verify a new face. An authorized visible track skips further ArcFace inference while ByteTrack and face detection continue. Loss, reconnect, gallery/model replacement, or policy changes invalidate the relevant continuity or published decision.

Unknown decisions require **five consecutive clean EMA comparisons below the unknown threshold**, not merely five total samples followed by one failure. A gray-band or qualifying match resets the failure streak. Rejected crops do not count, and an empty gallery stays pending. Current cosine and margin thresholds remain configurable.

The default mode now saves a session summary after **15 minutes without a permitted sighting**, in **Lab sessions**. See [Session pipeline](SESSION_PIPELINE.md). Optional daily attendance is saved once per identity per **Asia/Kuala_Lumpur calendar day**, across cameras. Repeated observations use bounded RAM deduplication and do not insert a new attendance row every frame. Records include the profile details available when the decision was recorded; later edits do not rewrite history. Attendance and activity CSV export remain available.

## Whole-lab presence

Overview shows **Recently seen**, deduplicating registered, permitted identities across cameras. The default window is **30 seconds**, adjustable in Facility. Each row shows the person, role/session, latest sighting age, and camera names.

This is an estimate based on recognized face sightings. A person hidden from every camera, facing away, or failing the quality gate can expire from the list while still inside the lab. It is not an exact entry/exit count. Camera coverage and the presence timeout should be chosen for the room.

## Restricted zones and Armed Mode

Open a camera's **Edit zones** control, start the camera, and load its snapshot. Click polygon corners around equipment or racks; choose **Finish polygon**, then **Save zones**. Undo/clear a draft, disable a zone, or remove it before saving. Polygons use normalized image coordinates and cannot cross themselves. They are separate from the camera's face-recognition ROI.

Zone checks use the foot point of a separately detected body. A review requires a fresh same-frame association with an unrecognized or access-denied face; pending faces and ambiguous body/face associations do not become confirmed zone offenders.

**Armed Mode** is for a closed lab. Any sampled human detection can create an after-hours review, including a recognized staff member. Human detection must be enabled before arming. Facility settings apply without restarting the normal face pipeline.

The bundled body detector is **OpenCV HOG on CPU**, sampled at **2 checks/second** by default. It runs only when armed or when an enabled restricted zone needs checking. It is an upright-pedestrian baseline and may miss seated, occluded, tiny, or unusual poses. Disable human detection to stop these additional checks; face recognition remains available. This implementation makes no 24 FPS or other CPU/GPU throughput guarantee.

## Incident evidence and cooldowns

Alerts supports text, day, and incident-type filtering and acknowledgment. Reviews can contain:

- A close face image, when a face is available.
- A vertical person-context strip centered on the observation.
- The full CCTV frame, preserving its view with reduced resolution.

Each JPEG is limited to a 960-pixel maximum side and 256 KiB. The default retention keeps image bundles for up to **7 days** and up to **500 alert records with images**; expired images are removed while incident metadata remains. An after-hours body detection without a face has no face crop. Existing older face-only reviews remain readable.

Unknown-face embeddings are cached only in RAM for **10 minutes**, with model-scoped cosine deduplication across cameras. They are not saved in the incident SQL database or sent to Telegram. The cooldown starts after local commit. Armed, zone, and access-denied events have a separate bounded incident cooldown, default 600 seconds. Queue and storage/delivery status remain visible in Alerts.

## Prepare Telegram delivery

No Telegram credentials were supplied during implementation, and no real supervisor messages were sent in testing. Delivery remains unconfigured until you supply a bot token and destination.

1. Create your bot and obtain its token using Telegram's [official BotFather tutorial](https://core.telegram.org/bots/tutorial#obtain-your-bot-token).
2. Have the supervisor open the bot and send `/start` or another message. A bot cannot initiate a private conversation itself. See [Telegram's bot introduction](https://core.telegram.org/bots#how-are-bots-different-from-humans).
3. Obtain the supervisor's destination chat ID from your own bot's incoming update (`message.chat.id`). The official [getUpdates reference](https://core.telegram.org/bots/api#getupdates) describes retrieval; if your bot already uses incoming webhooks, use that existing receiver's update instead.
4. Stop the dashboard, set these variables locally, and launch it from that same PowerShell window:

```powershell
$env:CHOKEPOINT_TELEGRAM_BOT_TOKEN = "REPLACE_WITH_YOUR_BOT_TOKEN"
$env:CHOKEPOINT_TELEGRAM_CHAT_ID = "REPLACE_WITH_DESTINATION_CHAT_ID"
.\Run.cmd
```

On the original developer setup, use `.\Start-GPU-Dashboard.cmd` in place of `Run.cmd` if that is your usual launcher. The portable ZIP uses `Setup.cmd`, then `Run.cmd`.

In **Performance → Supervisor review & webhook**, select **Telegram + dashboard** and apply. The stored fields are environment-variable names, not token/chat values. Alerts reports whether the destination is configured. Selecting Telegram enables delivery of eligible queued reviews as well as new ones; use **Dashboard only** while preparing the destination.

The background sender uploads available evidence as an album, or uses a single photo/text when fewer images exist. Captions identify incident time, camera/location, zone/reason where applicable, and alert ID. Network delivery runs separately from local persistence and inference, with a bounded retry budget and visible failures. Retrying a request after a network failure can duplicate a message that Telegram already accepted; the alert ID identifies the incident.

## Local storage and endpoints

With the normal `data/dashboard.json` state path, private records are stored in:

- `data/registry.sqlite3`: profiles, permissions, class rules, master embeddings, and registration audit.
- `data/gallery.npz`: the recognition gallery used by the model pipeline.
- `data/supervision.sqlite3`: attendance, incidents, evidence JPEGs, and delivery state.

For backups, stop the app and keep these files together with dashboard state. A custom state directory moves the two SQLite files beside that state file. Shareable release ZIPs exclude these local records, camera addresses, credentials, images, and runtime environments.

| Endpoint | Use |
| --- | --- |
| `GET /api/state` | Camera state, recent presence, and facility status |
| `GET/POST /api/people` | Read/create profile metadata |
| `PUT/DELETE /api/people/{identity}` | Edit or remove a profile/enrollment |
| `POST /api/people/enroll` | Multipart reference images and profile metadata |
| `GET /api/classes`, `PUT /api/classes/{lab_session}?enabled=false` | Read/change session access |
| `GET /api/registration-audit` | Read profile/class change history |
| `PUT /api/facility` | Apply facility settings |
| `PUT /api/cameras/{id}/zones` | Replace a camera's zone list |
| `GET /api/attendance`, `GET /api/attendance.csv` | Attendance and export |
| `GET /api/alerts?q=...&day=...&event_type=...` | Search incident history |
| `GET /api/alerts/{id}/image.jpg?kind=face` | Face evidence; also `frame` or `person_context` |
| `POST /api/alerts/{id}/acknowledge` | Acknowledge a review |

All controls retain the existing loopback host/origin boundary. See [portable setup](PORTABLE_SETUP.md) and [recognition/supervision details](SUPERVISION.md) for the underlying runtime and storage behavior.
