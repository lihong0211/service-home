# Local model memory optimization

**Goal:** Reduce idle service memory from the measured 10.2 GB while keeping local model features usable.

**Approach:** Load models on demand. Share a small thread-safe idle timer implementation between fine-tuning and MOSS-TTS. Start the default 300-second expiry only after the final active inference finishes. Clear model references before collecting garbage and releasing PyTorch GPU caches. Avoid a second base model unless comparison is explicitly requested.

**Tradeoff:** The first request after expiry reloads weights and takes longer. Keeping models warm gives faster initial responses but preserves the high idle memory footprint. Model subprocess isolation is unnecessary for this change.

**Constraints:** Preserve existing unrelated edits, model files, credentials and endpoint response shapes. Apply to service-home and the current doctor-dog-web frontend; do not change the former ai-dashboard application or select an unrelated task.json item.

## Implementation and validation

- [x] Add failing tests for overlapping users, stale timer callbacks, inference failures, stream cancellation and opt-in comparison.
- [x] Implement IdleResource and protect fine-tuning inference for the full lifetime of its worker threads.
- [x] Remove automatic MOSS startup preloading; protect synthesis workers and allow loading again after an idle expiry.
- [x] Adapt MOSS first-use availability and make frontend comparison explicit.
- [x] Run backend tests, frontend tests/build, and an independent concurrency review.
- [x] Restart the existing launchd service, verify public/local health and measure physical footprint.

## Review focus

- A client disconnect must not release models while a generation thread is running.
- A cancelled timer must not unload resources used by a newer request.
- Generation failures must terminate streaming consumers rather than leaving a busy lease forever.
- A cold MOSS model must remain available to the first user request.
- Plain non-streaming chat must preserve the selected adapter while loading one model.
- Partial worker startup failure must retain protection for all successfully started threads.

## Verification results

- Backend: 37 unittest cases passed, including the thread-start failure found during independent review.
- Frontend: 23 tests passed; TypeScript and the Vite production build passed.
- Live service: launchd restarted PID 44211 as PID 971. Physical footprint dropped from 10.2 GB to 542.3 MB. MOSS status confirms no eager model load; online reports availability and loaded reports weight residency, so existing clients can still start synthesis.
- Public knowledge graph overview still returns 100 movies, 1,595 entities and 2,925 relationships.
- Actual MPS smoke test in a separate process: 67,108,864 allocated bytes returned to zero after idle expiry. Driver allocations dropped from 1,082,621,952 to 491,520 bytes. The probe used a 0.25-second expiry; the live service retains the default 300 seconds.
- Frontend changes are included in existing commit 8601ef2 on codex/knowledge-graph-20261110; that commit also contains other work and is left intact.
