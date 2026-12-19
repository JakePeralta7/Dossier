import { useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Breadcrumbs,
  Card,
  CardBody,
  cn,
  EmptyState,
  ErrorState,
  Loading,
  PageLayout,
} from "@ui";
import { Mic, ScanFace } from "lucide-react";
import { useParams } from "react-router-dom";
import { operatorMessage } from "../api/errors";
import { jobStatusLabel } from "../api/format";
import { QUERY_KEYS } from "../api/query-keys";
import type { Voiceprint } from "../api/types";
import { episodeTrail } from "../components/breadcrumbs";
import { summarizeMapping } from "../features/mapping/summary";
import { useMappingCaseFile } from "../features/mapping/useMappingCaseFile";
import { useMappingReview } from "../features/mapping/useMappingReview";
import { CarryoverPanel } from "../features/review/CarryoverPanel";
import { CaseHeader } from "../features/review/CaseHeader";
import { FaceClusterQueue } from "../features/review/FaceClusterQueue";
import { FaceClusterSheet } from "../features/review/FaceClusterSheet";
import { MergeDialog } from "../features/review/MergeDialog";
import { SpeakerAuditSection } from "../features/review/SpeakerAudit";
import { SplitDialog } from "../features/review/SplitDialog";
import { SubjectQueue } from "../features/review/SubjectQueue";
import { SubjectSheet } from "../features/review/SubjectSheet";
import { UnattributedTurnsSection } from "../features/review/UnattributedTurns";
import { useEpisodeJobs } from "../features/timeline/useEpisodeJobs";
import "../features/review/case-file.css";

/**
 * Identity review page: composes the case-file read/reconciliation hook, the
 * review write-session hook and the pure summary derivation, then renders JSX.
 */
export function MappingPage() {
  const { id = "" } = useParams<{ id: string }>();
  const { jobs, refresh: refreshJobs } = useEpisodeJobs(id);
  const completedJobs = jobs
    .filter((job) => job.status === "succeeded")
    .map((job) => job.id)
    .join(",");
  const caseFile = useMappingCaseFile(id, completedJobs);
  const review = useMappingReview({ id, caseFile, jobs, refreshJobs });
  const queryClient = useQueryClient();
  const { clearedCount, faceCount, voiceCount, disabledReason } = summarizeMapping({
    subjects: caseFile.subjects,
    drafts: caseFile.drafts,
    rows: caseFile.rows,
    faceClusters: caseFile.faceClusters,
    voiceprintsFor: (personId) =>
      queryClient.getQueryData<Voiceprint[]>(QUERY_KEYS.people.voiceprints(personId)),
    stampInProgress: review.savingCluster !== null,
  });
  const {
    episode,
    showName,
    subjects,
    faceClusters,
    faceOverview,
    faceUnavailable,
    suggestions,
    suggestionsUnavailable,
    seedProposals,
    carryoverPreview,
    tracks,
    people,
    coreLoading,
    coreError,
    dismissedClusters,
    selectedCluster,
    selectedFaceKey,
    attributionRefreshKey,
    load,
    updateDraft,
    selectSubject,
    setDismissedClusters,
  } = caseFile;
  const {
    announcement,
    exporting,
    exportError,
    exportJob,
    carryoverError,
    savingAny,
    mergeOpen,
    setMergeOpen,
    splitOpen,
    setSplitOpen,
    selected,
    selectedPersonName,
    selectedDraft,
    selectedDirty,
    selectedVoiceprints,
    voiceOnFile,
    canEnroll,
    selectedError,
    selectedFaceReady,
    selectedFace,
    selectedFaceError,
    runExport,
    selectFaceCluster,
    handleVoiceprintsChange,
    stamp,
    withdraw,
    confirmCarryover,
    handleMerged,
    handleSplit,
    handleFaceGroupingChanged,
    mergeFaceSuggestion,
    stampFaceAssignment,
    withdrawFaceAssignment,
    enrolFaceExemplar,
    enrolSeedProposal,
    runFaceAutoAssign,
    excludeFaceTrack,
  } = review;
  return (
    <PageLayout
      title="Identity review"
      subtitle={episode ? episode.title || "Episode" : "Episode"}
      maxWidth="xl"
      icon={<ScanFace className="text-fg-muted" size={22} />}
      breadcrumbs={
        <Breadcrumbs
          items={episodeTrail({
            showId: episode?.show_id,
            showName: episode?.show_name,
            seasonName: episode?.season_name,
            episodeTitle: episode?.title,
            episodeTo: `/episodes/${id}`,
            current: "Identity review",
          })}
        />
      }
    >
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        aria-label="Review updates"
        className="sr-only"
      >
        {announcement ? <span key={announcement.nonce}>{announcement.message}</span> : null}
      </div>
      {coreLoading ? (
        <Loading label="Loading case file…" />
      ) : coreError ? (
        <ErrorState error={coreError} onRetry={() => void load()} />
      ) : !episode ? null : (
        <div className="space-y-4">
          {exportError ? <Alert variant="danger">{exportError}</Alert> : null}

          {exportJob ? (
            <Card variant="bordered" padding="none">
              <CardBody>
                <div className="flex items-center justify-between gap-3 text-sm">
                  <span className="font-medium text-fg">Label export</span>
                  <span
                    className={exportJob.status === "failed" ? "text-danger-700" : "text-fg-muted"}
                  >
                    {jobStatusLabel(exportJob.status)} · {Math.round(exportJob.progress * 100)}%
                  </span>
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-bg-muted">
                  <div
                    className={cn(
                      "h-full rounded-full transition-[width]",
                      exportJob.status === "failed" ? "bg-danger-500" : "bg-accent-500",
                    )}
                    style={{
                      width: `${Math.max(0, Math.min(100, exportJob.progress * 100))}%`,
                    }}
                  />
                </div>
                {exportJob.status === "failed" && exportJob.message ? (
                  <p className="mt-1 truncate text-xs text-fg-muted">
                    {operatorMessage(exportJob.message)}
                  </p>
                ) : null}
              </CardBody>
            </Card>
          ) : null}

          {subjects.length === 0 && faceClusters.length === 0 ? (
            <Card variant="bordered" padding="none">
              <CardBody>
                <EmptyState
                  title="No subjects yet"
                  description="Run diarization on the episode to create subjects, then reload this page. Face clusters appear after face detection runs."
                  icon={<Mic size={28} />}
                />
              </CardBody>
            </Card>
          ) : (
            <div className="case-file">
              <CaseHeader
                episode={episode}
                showName={showName}
                subjects={subjects}
                clearedCount={clearedCount}
                faceCount={faceCount}
                voiceCount={voiceCount}
                disabledReason={disabledReason}
                exporting={exporting}
                onExport={() => void runExport()}
              />

              {carryoverPreview && carryoverPreview.rows.length > 0 ? (
                <div className="mt-4">
                  <CarryoverPanel
                    preview={carryoverPreview}
                    people={people}
                    saving={savingAny}
                    error={carryoverError}
                    onConfirm={(selections) => void confirmCarryover(selections)}
                  />
                </div>
              ) : null}

              <div className="mt-4 grid gap-4 lg:grid-cols-4">
                <div className="min-w-0 space-y-4 lg:col-span-1">
                  {subjects.length > 0 ? (
                    <SubjectQueue
                      loading={coreLoading}
                      subjects={subjects}
                      selectedCluster={selectedFace ? null : selectedCluster}
                      onSelect={selectSubject}
                    />
                  ) : null}
                  <FaceClusterQueue
                    loading={coreLoading}
                    clusters={faceClusters}
                    selectedKey={selectedFaceKey}
                    onSelect={selectFaceCluster}
                    unavailable={faceUnavailable}
                    seedProposals={seedProposals}
                    autoAssigning={savingAny}
                    onAutoAssign={() => void runFaceAutoAssign()}
                    onEnrolSeed={(personId, clusterKey) =>
                      void enrolSeedProposal(personId, clusterKey)
                    }
                  />
                  <SpeakerAuditSection episodeId={episode.id} refreshKey={attributionRefreshKey} />
                  <UnattributedTurnsSection
                    episodeId={episode.id}
                    refreshKey={attributionRefreshKey}
                  />
                </div>
                <div className="min-w-0 lg:col-span-3">
                  {selectedFace ? (
                    <FaceClusterSheet
                      key={`${selectedFace.key}:${[...selectedFace.track_ids].sort().join(",")}`}
                      cluster={selectedFace}
                      clusters={faceClusters}
                      suggestions={faceOverview?.suggestions ?? []}
                      conflicts={faceOverview?.conflicts ?? []}
                      people={people}
                      tracks={tracks}
                      sources={episode.sources}
                      excludedTrackIds={faceOverview?.excluded_track_ids ?? []}
                      episodeId={episode.id}
                      saving={savingAny}
                      error={selectedFaceError}
                      onStampAssignment={(personId) => void stampFaceAssignment(personId)}
                      onWithdrawAssignment={() => void withdrawFaceAssignment()}
                      onEnrolExemplar={(personId) => void enrolFaceExemplar(personId)}
                      onExcludeTrack={(trackId, excluded) =>
                        void excludeFaceTrack(trackId, excluded)
                      }
                      onMergeSuggestion={(intoKey) => mergeFaceSuggestion(intoKey)}
                      onGroupingChanged={(newKey, message) =>
                        handleFaceGroupingChanged(newKey, message)
                      }
                    />
                  ) : selected ? (
                    <SubjectSheet
                      subject={{ ...selected, personName: selectedPersonName }}
                      draft={selectedDraft}
                      dirty={selectedDirty}
                      people={people}
                      showId={episode.show_id}
                      tracks={tracks}
                      faceClusters={faceClusters}
                      faceReady={selectedFaceReady}
                      sources={episode.sources}
                      episodeId={episode.id}
                      episodeDurationS={episode.duration_s ?? 0}
                      voiceprints={selectedVoiceprints}
                      voiceOnFile={voiceOnFile}
                      canEnroll={canEnroll}
                      suggestions={suggestions}
                      suggestionsUnavailable={suggestionsUnavailable}
                      suggestionsDismissed={dismissedClusters.has(selected.cluster)}
                      saving={savingAny}
                      stampError={selectedError}
                      onPersonChange={(personId) => updateDraft(selected.cluster, { personId })}
                      onPeopleChange={() =>
                        void queryClient.invalidateQueries({
                          queryKey: QUERY_KEYS.people.list(episode.show_id),
                        })
                      }
                      onDismissSuggestions={() =>
                        setDismissedClusters((current) => new Set(current).add(selected.cluster))
                      }
                      onOpenMerge={() => setMergeOpen(true)}
                      onOpenSplit={() => setSplitOpen(true)}
                      onStamp={() => void stamp()}
                      onWithdraw={() => void withdraw()}
                      onVoiceprintsChange={handleVoiceprintsChange}
                    />
                  ) : (
                    <Card variant="bordered" padding="none">
                      <CardBody>
                        <p className="text-sm text-fg-muted">
                          Select a subject or a face cluster from the queue to review it. On a
                          narrow screen, use the queue strip above this panel.
                        </p>
                      </CardBody>
                    </Card>
                  )}
                </div>
              </div>

              {selected && !selectedFace ? (
                <MergeDialog
                  open={mergeOpen}
                  episodeId={id}
                  subjects={subjects}
                  currentCluster={selected.cluster}
                  onOpenChange={setMergeOpen}
                  onMerged={(intoCluster) => void handleMerged(intoCluster)}
                />
              ) : null}
              {selected && !selectedFace ? (
                <SplitDialog
                  open={splitOpen}
                  episodeId={id}
                  subject={selected}
                  onOpenChange={setSplitOpen}
                  onSplit={(newCluster) => void handleSplit(newCluster)}
                />
              ) : null}
            </div>
          )}
        </div>
      )}
    </PageLayout>
  );
}
