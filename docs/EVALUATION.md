# Competition evaluation plan

Treat the current pipeline as a baseline to measure. Freeze the model files, their hashes, configuration, dependency versions, and hardware before producing a score table. Do not report a tracking or end-to-end speed target before measuring it on the actual demo machine.

## Data and splits

Use consenting volunteers and record representative walking clips at the intended chokepoint: near/far faces, different lighting, glasses, partial occlusion, turns, pairs passing together, and entry/exit from the ROI. Include people who are not in the gallery. Keep each uninterrupted track/clip in one split; adjacent frames must not leak across splits.

Use separate development and final-test people when enough volunteers are available. For each split's known identities, enroll from a separate session and evaluate on later walking clips; never use the same frames for enrollment and testing. Reserve additional identities as open-set unknowns. Tune gates, EMA settings, cosine threshold, and ambiguity margin only on development data, then freeze them for the final test. If the same roster must be used throughout, split by capture session and disclose that identity-level generalization was not tested.

Annotate ground-truth face boxes, identity or unknown, and track associations. Record visibility and difficult conditions so errors can be examined by scenario. Tracklets are sequences of visible faces; a hidden face need not retain the same track ID after a long gap.

## Accuracy and tracking

Report counts and denominators alongside rates:

| Measure | Definition for this demo |
| --- | --- |
| False acceptance rate (FAR) | Fraction of explicitly defined impostor comparisons accepted in a verification-style test |
| False rejection rate (FRR) | Fraction of genuine comparisons rejected at the same threshold |
| Unknown false identification rate | Fraction of unknown test tracklets assigned any enrolled identity |
| Known misidentification rate | Fraction of known test tracklets assigned the wrong identity |
| Known rejection/no-decision rate | Fraction of known tracklets never obtaining the correct confirmed label |
| Time to first correct confirmation | Time from the first eligible visible face until a correct provisional confirmation |
| Identity switches and fragmentation | Changes of associated ground-truth identity and number of tracklets per visible ground-truth trajectory |
| Gate coverage | Fraction of detected faces passing each quality check and fraction of tracklets producing enough embeddings |

Open-set identification searches a whole gallery; its error rates differ from pairwise verification FAR/FRR. State gallery size, known/unknown counts, sampling unit, and how repeated per-frame observations are collapsed into tracklet decisions. Report both correct coverage and errors so stricter gates cannot appear better solely by rejecting most faces. Show a threshold sweep on development data, choose an operating point, and report its held-out results without retuning.

Review ID-switch cases specifically: a mixed-identity EMA can produce plausible but incorrect similarity. EMA and repeated confirmation reduce some noise; they do not guarantee correct association. Check whether the system returns to unknown after contradictory evidence.

## Timing and resource use

Use a fixed video and an actual RTSP feed. Report CPU and GPU separately with CPU model, GPU model/VRAM, driver, ONNX Runtime provider, input/stream resolution, source FPS, detector size, gallery size, and number of visible faces. Separate initialization/warmup from steady-state results and include the run duration and sample count.

Measure p50 and p95 wall-clock latency for detection, tracking, quality, alignment/recognition, gallery/EMA decisions, and the complete processing loop. Also report processed FPS, capture rate, discarded live frames, reconnect count, CPU utilization, memory, and GPU utilization/VRAM. Recognition runs only every configured number of frames and only for accepted faces: report both inference-bearing-frame latency and all-frame latency.

Measure capture age at processing start and observation emission. The local timestamp begins when OpenCV returns a frame, so this measures local capture-to-output delay; camera encoding, network buffering, and decoder buffering before that timestamp are excluded. A true camera-to-output latency claim needs synchronized camera timestamps or an external timed visual reference. File decoding throughput is not a live-camera latency measurement.

Test disconnect/reconnect and check that the stream epoch changes, tracking/EMA resets, and old identity state is not carried to a new scene. Latest-frame buffering intentionally discards frames; report its effect on track fragmentation and confirmation time, especially when CPU inference cannot match camera FPS.

## Ablations

Run the same frozen clips with one change at a time:

1. Single-frame embeddings versus normalized EMA, holding recognition cadence fixed.
2. Size/confidence checks alone versus adding blur and pose gates.
3. Single matching decision versus repeated-match confirmation and ambiguity margin.
4. ArcFace versus a verified AdaFace ONNX export, with a separate compatible gallery and development calibration for each.
5. CPU versus CUDA with the same model, video, detector size, and recognition cadence.

For every comparison, show identification errors, unknown rejection, decision coverage, confirmation time, and latency. An improvement should remain useful under the competition's time and accuracy requirements, rather than optimizing a single metric by withholding most decisions.

## Reproducible demo

Keep a short consented fallback video and a saved configuration for use if the venue network fails. Before presenting, run doctor, verify the actual inference providers, enroll a small gallery, check known and unknown volunteers, and repeat a camera reconnect. Save a final results table with the frozen configuration and hashes. The current repository has model-free tests; real-model accuracy, target-GPU execution, and RTSP behavior must be established by these experiments.
