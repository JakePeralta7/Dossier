# Identity review

The review page is the human step between diarization and label export: every
speaker cluster in an episode must be identified and cleared before its labels
can leave the system. It lives at `/episodes/:id/mapping` in the SPA (the
`Review lineup` link on an episode) and is titled **Identity review**.

## One subject at a time

The page turns each cluster with turns or a match row into a **subject** and
shows them in a queue, one sheet at a time.

- Subjects are numbered `SUBJECT 01`, `SUBJECT 02`, … by their first turn, so
  the numbering is stable across reloads.
- The queue card carries the assigned face thumbnail (or a silhouette), the
  tentative person or a redaction bar, the filed status (`Cleared`,
  `Identified`, `Unreviewed`) and the airtime.
- Selecting a card opens that subject's case file: the face exhibit, the voice
  exhibit, the identity and stamp panel, and the evidence ledger.
- `j`/`k` and the arrow keys move through the queue while the queue itself is
  focused. They are inactive while focus is inside an editable field, a dialog
  or a combobox/listbox popup. Clicking a card selects it. The queue keeps the
  selection as its active option, and every control in the sheet is a normal
  tab stop.
- A `Keyboard shortcuts` switch above the queue turns the single-character
  shortcuts (`j`/`k`) off and on. The arrow keys keep moving a focused queue
  either way, since WCAG 2.1.4 covers character keys, not arrow navigation. The
  choice is persisted in `localStorage` under `dossier.review.shortcuts` with
  the value `on` or `off` (default `on`). With the shortcuts off, every queue
  card is a normal tab stop, so the queue stays keyboard reachable.

## Face clusters

Faces are grouped into identity clusters before anyone is assigned to them
(`app/services/face_clusters.py`, read through
`GET /api/episodes/{episode_id}/face-clusters`). Grouping never names a person;
assigning a cluster to someone is a separate write, and the two are kept apart
on purpose.

- **Average linkage on pooled embeddings** across all angles. Two clusters may
  merge only when the average cosine similarity over every cross pair clears
  `t_avg = min(0.95, floor + 0.15)` and the weakest cross pair clears
  `floor` (the resolved face threshold, `0.65` from settings when no face model
  is calibrated). A cluster holding an embedding-less track is never scored.
- **A margin between competing merges.** When two valid merges contend for the
  same cluster and their averages are closer than the resolved margin, the
  merge is refused. A *sibling* merge - the same person on another camera, whose
  other track is itself mergeable - is not a competing alternative: three
  cameras of one face would otherwise tie each other out and stay singletons.
  This follows Immich's DBSCAN-derived facial recognition, which links core
  points transitively and applies no margin at all.
- **Hard cannot-links.** Two tracks of one source detected at a shared sampled
  timestamp are two faces and never merge; legacy tracks without per-detection
  timestamps fall back to interval overlap.
- **Operator actions are constraints.** Tracks an operator merged carry an
  operator label and are pre-merged as one chunklet (a chunklet that contradicts
  a cannot-link is surfaced as a conflict), and cluster assignments form
  must-links that survive re-clustering. Different operator labels never
  re-merge.
- **Full recompute, deterministic.** Every read recomputes from the pairwise
  matrix with tracks in canonical order, so the same data always yields the same
  clusters and keys. Clusters that clear no bar stay singletons, and the
  below-bar pairs are returned as ranked merge suggestions for the operator.

## Clearance is strict

A subject is cleared only when all of these hold:

- a match row exists and is **confirmed**,
- the match names a **person**,
- the person has **face evidence** in the episode: a face track on the match
  row, or a confirmed face-cluster assignment to the same person
  (`face_identity_match`),
- the person has at least one **voiceprint**.

There are no waivers and no forced confirmations. If a subject cannot meet all
three gates, the export stays blocked.

## Voiceprints are show-scoped

A voiceprint belongs to a person, and a person belongs to a show. A sample from
**any** episode of the show satisfies the voice gate for every episode of that
show, not only the one being reviewed. Enrolling the episode currently under
review is therefore optional enrichment: the voice exhibit shows the newest
sample's date and whether it came from this episode. When the person has no
sample at all, stamping enrolls this episode first (which needs an isolated mic
source for the subject). A subject without a mic source cannot enroll a new
sample, but it can still be stamped when that person already has a show-scoped
voiceprint; without either, voice evidence is unavailable and stamping is
blocked.

## The export gate

`Export labels` stays disabled until every subject is cleared, no draft has
unsaved changes and no stamp is in progress. The reason under the button names
each unresolved subject and what it is missing (for example
`Moran has no face`).

The API enforces the same rule, so a direct request cannot bypass the UI:

```
POST /api/episodes/{episode_id}/export
```

- While any cluster is unresolved the route returns **409** with the normal
  domain-error body. Its `detail` starts `the episode is not ready to export;
  resolve every cluster first:` and lists each cluster with its missing
  evidence (`no match`, `unconfirmed`, `no person`, `no face`,
  `no voiceprint`). No job is created.
- Consent is a second gate, checked by the export task before it writes:
  every confirmed person must have an active consent record for the `labels`
  purpose (see `docs/data-governance.md`). A withdrawn, expired, missing or
  unscoped record fails with **409**, names every offending person, and writes
  no label files.
- To resolve it, clear every listed cluster on the review page (person, face
  and voice) and record active consent for each person, then export again.
- When every cluster is cleared the route returns **202** with the
  `export_labels` job, and the export job card appears on the page. A repeated
  request reuses the existing job; a failed export can be re-requested.

## Export integrity

An export is a set, not a pile of files. `labels/` always contains all five of
`turns.rttm`, `turns.uem`, `people.json`, `faces.json` and `manifest.json`, or
none of them: the service writes a complete sibling temporary tree, fsyncs it,
and swaps it into place with directory renames. A crash before the swap leaves
the previous complete set untouched.

- `manifest.json` records the Dossier version, the export time, each data
  file's SHA-256 and byte size, a clearance snapshot (cluster, person, face
  track, whether a voiceprint exists, confirmed) and a roster digest. It never
  contains embeddings, face geometry, consent evidence or consent dates.
- The clearance and roster digests are SHA-256 over canonical JSON, so two
  exports can be compared without reading the roster itself.
- `turns.rttm` writes NIST's three decimal places and drops turns whose end is
  not after their start, so there are no zero-duration records.
- `turns.uem` has one line, `<episode id> 1 0.000 <duration>`: the episode
  duration when known, else the last turn end, else `0.000`.
- The downstream consumer handoff gets the same treatment: `manifest.json` hashes every
  file in the tree, `THIRD_PARTY_NOTICES.md` carries the licence list, and the
  seed is opened with foreign keys on and verified (`integrity_check`,
  `foreign_key_check`, `application_id`, `user_version`) before it is
  published. Stale temporary trees older than a day are swept after a
  successful publish.

## Identity writes are serialized and audited

Every write that changes a cluster's identity - stamping or clearing a match,
unconfirming, merging two clusters or splitting turns out of one - takes a
per-episode row lock before it reads. Two reviewers working on the same episode
therefore queue up instead of overwriting each other, and a confirmation is
never silently lost. A write that loses a race with a database conflict or
deadlock returns **409** with `retry the operation` in the detail; retrying
shows the current state.

Merging and splitting are the reversible pair of repairs:

- `POST /api/episodes/{episode_id}/clusters/merge` moves every turn of one
  cluster into another and carries the match over.
- `POST /api/episodes/{episode_id}/matches/{cluster}/split` with
  `{"turn_ids": [...], "new_cluster": null}` moves only the named turns into a
  new cluster (`<cluster>:s<n>` by default) and leaves an unconfirmed match
  with no person or face there for review.

Each write also appends a `match_event` audit row in the same transaction:
the action (`assign`, `confirm`, `unconfirm`, `merge`, `split`), the cluster
(and the merge/split source), the person and face track ids, and a payload with
the before/after match snapshots and moved turn ids. The payload never contains
embeddings, voiceprints or face images.

Deleting a person cascades to their matches and biometric samples
(`person_match.person_id` is `ON DELETE CASCADE`), so a deleted person can
never leave a confirmed match with no person behind it.

## Low-signal warning

The voice exhibit warns when a subject has less than a minute of speech across
all of its turns:

> Low signal: only 12s of speech across 3 turns. Treat this voice exhibit as
> weak evidence.

The warning is advisory; it does not itself block stamping. A short or quiet
sample makes the voiceprint less trustworthy, so:

- audition the clip and confirm the voice is really intelligible before relying
  on it;
- corroborate the voice with a face that clearly matches the same person;
- for a genuinely quiet mic, fix the source (gain, cabling, re-record) and
  re-run ingest/analysis rather than forcing a clearance;
- if the clip is silent because the source is wrong, do not clear the subject.

## Statistics definitions

Episode, season and show statistics (GET /api/episodes/{id}/stats,
GET /api/shows/{id}/seasons/{season_id}/stats, GET /api/shows/{id}/stats)
are computed in app/services/stats.py from materialised tables and stored
artifacts only (resolved speaker turns, face tracks and their confirmed
assignments, the stored transcript, analysis/asd.json, speaker-audit rows
and the identity-review clearance overview). No model runs at request time.
Names below keep AMI/NIST conversation-analysis conventions as the reference
frame; every constant was validated for magnitude against the pilot episode
S7E10 (5,591.686 s, 8,399 resolved mic turns, 1,444 transcript segments).

### Constants

| Constant | Value | Rationale | S7E10 pilot magnitude |
| --- | --- | --- | --- |
| SEGMENT_JOIN_GAP_S | 0.3 s | Same-speaker fragments separated by at most 300 ms are one utterance for event counting (the Task 4 voice-window join precedent). Speaking seconds still use the raw resolved-turn union, so joins never invent speaking time. | 8,399 raw turns become 5,326 gap-joined segments. |
| MIN_OVERLAP_EVENT_S | 0.3 s | Turn-transition overlaps up to roughly 200 ms are normal floor transfer, not talk-over; shorter intersections are micro-overlaps. This one floor governs three things: overlap seconds (headline and pairwise intersections under 0.3 s contribute no seconds), pairwise talk-over events, and the minimum actual overlap a successful interruption must show. | 16,177 directional talk-over events across ordered pairs (bleed-inflated, see below). |
| INTERRUPT_GRACE_S | 1.0 s | An interruption counts as successful only when the actual overlap lasts at least MIN_OVERLAP_EVENT_S (0.3 s), the interrupted speaker stops within 1.0 s of the onset, and the interrupter continues at least INTERRUPT_MIN_CONTINUE_S past that stop. Attempts are per (onset, victim) pair and stay an upper bound. | 16,383 attempts (per victim pair), 303 successful (1.85%). |
| INTERRUPT_MIN_CONTINUE_S | 1.0 s | The interrupter must continue at least 1.0 s past the interrupted speaker's end to count as taking the floor. | Included in the 303 above. |
| BACKCHANNEL_MAX_S | 1.0 s | Backchannels are the brief short-turn class under 1 s that overlap another person's ongoing turn without taking the floor. | 908 candidate backchannels. |
| ASD_FPS (existing) | 25 fps | Chunked ASD entries place frame i at start_s + i / 25 (the app/services/tracks.py timeline). | Legacy file: 0 chunked entries, so scored share is honestly 0%. |

### Metric definitions

- Speaking seconds per person: the union (not the sum) of that person's
  resolved turns (speaker_turn.resolved_person_id). Speaking share is
  that person's seconds divided by the total attributed speaking seconds
  across all people - the sum of the per-person unions, which double-counts
  time where unions overlap (under mic bleed, almost everywhere) and is
  therefore not a share of runtime. Shares are recomputed from totals in
  every rollup (never an average of percentages); compare words/min for the
  discriminating floor-time distribution. Turn count, mean/median turn
  duration and longest monologue use the raw resolved turns of the person.
- Words per person: whitespace tokens (text.split()) over transcript
  segments attributed to the person by the Task 5 segment rule. Words/min
  divides by that person's attributed segment seconds, so the numerator and
  denominator come from the same segments.
- Overlap seconds: overlapped_s is the time at least two attributed
  people's raw speaking unions are active at once, counting only
  activity stretches of at least MIN_OVERLAP_EVENT_S. The pairwise matrix
  reports, per ordered pair, the intersection seconds of the two people's
  raw unions (intersection intervals under MIN_OVERLAP_EVENT_S excluded,
  symmetric across directions). Gap-joined segments contribute no overlap
  seconds - joining would fill same-speaker gaps and manufacture overlap
  across them. Directional talk-over events are the exception: they are
  onset counts on gap-joined segments at or above MIN_OVERLAP_EVENT_S
  (the later starter is the talker-over; simultaneous starts count for
  both directions).
- Interruptions: per ordered pair, an attempt is a segment onset by person
  B while person A's segment is active, counted per (onset, victim) pair -
  one onset against four active bleed segments counts four attempts, so
  attempts and the derived rate are bleed-inflated upper bounds, not
  conversation counts. A success requires all of: at least
  MIN_OVERLAP_EVENT_S (0.3 s) of actual overlap between B's onset and A's
  active stretch (A does not stop within 0.3 s of the onset), A stopping
  within INTERRUPT_GRACE_S of B's onset, and B continuing at least
  INTERRUPT_MIN_CONTINUE_S past A's end. Per-person counts are as the
  interrupter (B); the rate is successful / attempted, pooled in rollups.
  Compare words/min and response latency, not the attempt rate.
- Backchannels: a gap-joined segment shorter than BACKCHANNEL_MAX_S
  that lies inside another person's ongoing segment (the other person is
  active at its start and still active at its end), counted once per segment.
- Silence: runtime minus the union of all speaker turns (attributed or
  not). Longest pause is the largest internal gap of that union.
- Response latency: the median gap between consecutive attributed
  transcript segments of different people (next segment start minus previous
  segment end, non-negative gaps only). Transcript segments are the only
  sequential floor in the materialised data: resolved mic segments overlap
  almost everywhere and have no floor to measure a response against.
- Screen seconds per person: the union of face-track intervals whose
  face_identity_match row is confirmed to that person, excluding
  operator-excluded tracks. Speaking-while-visible is the intersection of
  the speaking union and the screen union; its share divides by speaking
  seconds.
- Coverage: segment attribution counts/durations come from the enriched
  transcript; turn attribution and unattributed_s (union seconds of turns
  with no resolved person) come from speaker turns. The ASD scored share is
  the share of speaking-union time covered by chunked (timestamped)
  asd.json frame intervals; legacy untimestamped entries are excluded from
  the numerator and counted separately. Unassigned face clusters come from
  the face-clustering overview (clusters with no person). Clearance per
  person reuses identity-review logic (MatchService.overview plus
  missing_evidence): a person is cleared when every speaker cluster
  matched to them has no missing evidence. Audit flags join Task 4's
  episode_speaker_audit rows verbatim. Cast size is the number of people
  with attributed speaking time; appearances count episodes with speaking
  (resp. visible) seconds above zero.

### Bleed disclosure (read every pilot number above through this)

Per-mic VAD on lav microphones hears the room: on S7E10 each person's resolved
union is 4,673-4,877 s (84-87% of runtime), at least two people are active for
4,920.5 s on raw unions before the 0.3 s stretch filter (the API reports the
filtered 4,913.8 s / 87.9% of runtime; gap-joined segments would read a
manufactured 5,066.8 s / 90.6% and are no longer used for seconds), and every
person's screen union is
5,576.3 s (99.7% of runtime, since all five sit in frame on the wide angle).
Segment attribution confidence averages about 0.2 for the same reason. The
>= 6 dB dominance signal from Task 4 (some mic dominates by at least 6 dB in
80.7% of frames; 47-81% of each mic's VAD time happens while another mic
dominates) is not materialised, and computing it per stats request would
decode every microphone track of every episode in scope, so the stats surface
does not use it. Consequences, stated plainly: speaking seconds, overlap
seconds/events, interruptions and backchannels are bleed-inflated upper
bounds, not clean conversation measurements; words, attributed segment time,
segment confidence and transcript-floor latency are the cleaner floor-time
signal. If dominant-mic intervals are ever materialised per episode, overlap
and interruption counting should be redefined on them.
