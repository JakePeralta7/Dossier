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
- The Pensieve handoff gets the same treatment: `manifest.json` hashes every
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
