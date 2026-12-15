import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, Button } from "@ui";
import { Pause, Play } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api/client";
import { formatDuration, formatTimestamp } from "../../api/format";
import { QUERY_KEYS } from "../../api/query-keys";
import type { Source, SpeakerTurn, Voiceprint } from "../../api/types";
import { clipRange, latestVoiceprint, presenceBins } from "./review";

/** Bins in the presence strip: one bar per time slice of the full episode. */
const PRESENCE_BINS = 180;
/** Longest audition window, in seconds. */
const CLIP_SECONDS = 12;
/** Speaking time below this is too thin to trust as voice evidence. */
const LOW_SIGNAL_SECONDS = 60;

export interface VoiceEvidenceProps {
  subjectCode: string;
  personId: string;
  episodeId: string;
  cluster: string;
  turns: SpeakerTurn[];
  speakingS: number;
  episodeDurationS: number;
  micSource: Source | null;
  voiceprints: Voiceprint[] | undefined;
  onVoiceprintsChange: (personId: string, prints: Voiceprint[]) => void;
}

function sampleDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "date unknown";
  return date.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
  });
}

/** Readable text for the media element's failure code. */
function mediaErrorMessage(error: MediaError | null): string {
  if (!error) return "The isolated voice track could not be played. Try again.";
  if (error.code === error.MEDIA_ERR_ABORTED)
    return "Playback of the isolated voice track was aborted.";
  if (error.code === error.MEDIA_ERR_NETWORK) {
    return "The isolated voice track could not be downloaded. Check the connection and try again.";
  }
  if (error.code === error.MEDIA_ERR_DECODE)
    return "The isolated voice track could not be decoded.";
  if (error.code === error.MEDIA_ERR_SRC_NOT_SUPPORTED) {
    return "The isolated voice track is missing or not a supported audio format.";
  }
  return "The isolated voice track could not be played. Try again.";
}

/**
 * Voice half of the subject sheet: the presence strip across the full
 * episode, a 12-second audition of the subject's mic channel, and the
 * show-scoped voiceprint state. It only reads evidence and reports a changed
 * voiceprint list; persisting identity belongs to the stamp action.
 */
export function VoiceEvidence({
  subjectCode,
  personId,
  episodeId,
  cluster,
  turns,
  speakingS,
  episodeDurationS,
  micSource,
  voiceprints,
  onVoiceprintsChange,
}: VoiceEvidenceProps) {
  const queryClient = useQueryClient();
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const personRef = useRef(personId);
  const [playing, setPlaying] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [enrolling, setEnrolling] = useState(false);
  const [enrollError, setEnrollError] = useState<string | null>(null);
  const [enrollNote, setEnrollNote] = useState<string | null>(null);
  const enrollMut = useMutation({
    mutationFn: (vars: { personId: string; episodeId: string; cluster: string }) =>
      api.enrollVoice(vars.personId, vars.episodeId, vars.cluster),
  });

  const clip = useMemo(() => clipRange(turns, CLIP_SECONDS), [turns]);
  const bins = useMemo(
    () => presenceBins(turns, episodeDurationS, PRESENCE_BINS),
    [turns, episodeDurationS],
  );
  const clipLength = clip ? Math.max(0, clip.endS - clip.startS) : 0;
  const streamId = micSource ? `${episodeId}:${micSource.id}` : "";
  const runtimeLabel = episodeDurationS > 0 ? formatDuration(episodeDurationS) : null;
  const speechTime = speakingS > 0 ? formatDuration(speakingS) : "0s";
  const latest =
    voiceprints && voiceprints.length > 0 ? latestVoiceprint(voiceprints, episodeId) : null;

  useEffect(() => {
    personRef.current = personId;
  }, [personId]);

  // A new subject means a new stream: stop the old clip on change and unmount.
  useEffect(() => {
    const audio = audioRef.current;
    return () => audio?.pause();
  }, [streamId]);

  // Reset the transport whenever the subject (and so the stream) changes.
  useEffect(() => {
    setPlaying(false);
    setElapsed(0);
    setAudioError(null);
  }, [cluster, streamId]);

  // Load this person's voiceprints once (query cache keyed by person); the
  // parent cache (voiceprints prop) short-circuits the fetch when present.
  const voiceprintsQuery = useQuery({
    queryKey: QUERY_KEYS.people.voiceprints(personId),
    queryFn: ({ signal }) => api.listVoiceprints(personId, signal),
    enabled: Boolean(personId) && voiceprints === undefined,
    retry: false,
  });
  useEffect(() => {
    if (voiceprintsQuery.data && voiceprints === undefined && personId) {
      onVoiceprintsChange(personId, voiceprintsQuery.data);
    }
  }, [voiceprintsQuery.data, voiceprints, personId, onVoiceprintsChange]);
  useEffect(() => {
    if (voiceprintsQuery.error) {
      setFetchError(
        voiceprintsQuery.error instanceof Error
          ? voiceprintsQuery.error.message
          : "Could not load voiceprints.",
      );
    }
  }, [voiceprintsQuery.error, personId]);

  // Local enrollment messages belong to one person only.
  useEffect(() => {
    setFetchError(null);
    setEnrollError(null);
    setEnrollNote(null);
    setEnrolling(false);
  }, [personId]);

  const playClip = async () => {
    const audio = audioRef.current;
    if (!audio || !clip || clipLength <= 0) return;
    setAudioError(null);
    if (audio.currentTime < clip.startS || audio.currentTime >= clip.endS) {
      audio.currentTime = clip.startS;
    }
    try {
      await audio.play();
      setPlaying(true);
    } catch {
      setPlaying(false);
      setAudioError(mediaErrorMessage(audio.error));
    }
  };

  const pauseClip = () => {
    audioRef.current?.pause();
    setPlaying(false);
  };

  const handleTimeUpdate = () => {
    const audio = audioRef.current;
    if (!audio || !clip) return;
    if (audio.currentTime >= clip.endS) {
      audio.pause();
      audio.currentTime = clip.startS;
      setPlaying(false);
      setElapsed(0);
      return;
    }
    setElapsed(Math.min(Math.max(0, audio.currentTime - clip.startS), clipLength));
  };

  const handleEnded = () => {
    // Natural end (the source ran out before the clip window): rewind so the
    // next press starts from the beginning of the audition.
    const audio = audioRef.current;
    if (audio && clip) audio.currentTime = clip.startS;
    setPlaying(false);
    setElapsed(0);
  };

  const enroll = async () => {
    if (!micSource || !personId) return;
    const target = personId;
    setEnrolling(true);
    setEnrollError(null);
    setEnrollNote(null);
    try {
      const created = await enrollMut.mutateAsync({ personId: target, episodeId, cluster });
      if (personRef.current === target) setEnrollNote("Enrolled this episode.");
      try {
        const prints = await queryClient.fetchQuery({
          queryKey: QUERY_KEYS.people.voiceprints(target),
          queryFn: ({ signal }) => api.listVoiceprints(target, signal),
          staleTime: 0,
        });
        onVoiceprintsChange(target, prints);
      } catch {
        // The enrollment succeeded; keep the created sample as the cache
        // entry so a failed refresh cannot revert the exhibit to "Not
        // enrolled" or report the enrollment as failed.
        onVoiceprintsChange(target, [created]);
      }
    } catch (error) {
      if (personRef.current === target) {
        setEnrollError(error instanceof Error ? error.message : "Could not enroll this episode.");
      }
    } finally {
      if (personRef.current === target) setEnrolling(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="space-y-2">
        {micSource ? (
          <>
            <audio
              ref={audioRef}
              preload="none"
              aria-label={`Voice audition for ${subjectCode}`}
              src={api.mediaUrl(episodeId, micSource.id)}
              onTimeUpdate={handleTimeUpdate}
              onEnded={handleEnded}
              onPause={() => setPlaying(false)}
              onError={() => {
                setPlaying(false);
                setAudioError(mediaErrorMessage(audioRef.current?.error ?? null));
              }}
            />
            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant="secondary"
                size="xs"
                disabled={clipLength <= 0}
                startIcon={playing ? <Pause size={14} /> : <Play size={14} />}
                onClick={() => (playing ? pauseClip() : void playClip())}
              >
                {playing ? "Pause clip" : "Play clip"}
              </Button>
              {clip ? (
                <span className="case-meta">
                  {formatTimestamp(elapsed)} / {formatTimestamp(clipLength)} · clip{" "}
                  {formatTimestamp(clip.startS)}–{formatTimestamp(clip.endS)}
                </span>
              ) : (
                <span className="case-meta">No speaking turns to audition</span>
              )}
            </div>
            {audioError ? (
              <Alert variant="danger" role="alert">
                {audioError}
              </Alert>
            ) : null}
          </>
        ) : (
          <p className="text-sm text-fg-muted">No isolated voice track for this subject.</p>
        )}

        {speakingS < LOW_SIGNAL_SECONDS ? (
          <Alert variant="warning" role="status">
            Low signal: only {speechTime} of speech across {turns.length}{" "}
            {turns.length === 1 ? "turn" : "turns"}. Treat this voice exhibit as weak evidence.
          </Alert>
        ) : null}

        <div className="space-y-1">
          <div
            className="case-presence"
            role="img"
            aria-label={
              runtimeLabel
                ? `${subjectCode} speaking presence across the full ${runtimeLabel} runtime`
                : `${subjectCode} speaking presence across the episode`
            }
            style={{ gridTemplateColumns: `repeat(${bins.length}, minmax(0, 1fr))` }}
          >
            {bins.map((value, index) => (
              <span
                key={index}
                aria-hidden="true"
                data-empty={value === 0 ? "true" : undefined}
                className="case-presence-bar"
                style={{ height: `${Math.round(value * 100)}%` }}
              />
            ))}
          </div>
          <p className="case-meta">Full runtime {runtimeLabel ?? "unknown"}</p>
        </div>
      </div>

      <div className="space-y-2 border-t border-border pt-3">
        <p className="case-meta">Voiceprint</p>

        {personId && voiceprints === undefined ? (
          fetchError ? (
            <div className="space-y-2">
              <p role="alert" className="text-sm text-danger-700">
                {fetchError}
              </p>
              <Button
                size="xs"
                variant="secondary"
                onClick={() => {
                  setFetchError(null);
                  void voiceprintsQuery.refetch();
                }}
              >
                Retry
              </Button>
            </div>
          ) : (
            <p className="text-sm text-fg-muted">Checking voiceprint…</p>
          )
        ) : null}

        {personId && voiceprints?.length === 0 ? (
          <div className="space-y-2">
            <p className="text-sm font-medium text-fg">Not enrolled</p>
            {micSource ? (
              <>
                <p className="text-sm text-fg-muted">
                  No sample on file. Stamping will enroll this episode first.
                </p>
                <Button
                  size="xs"
                  variant="secondary"
                  loading={enrolling}
                  onClick={() => void enroll()}
                >
                  Enroll this episode
                </Button>
              </>
            ) : (
              <p className="text-sm text-fg-muted">
                No isolated voice track for this subject, so this episode cannot be enrolled. Voice
                evidence is unavailable and stamping is blocked.
              </p>
            )}
            {enrollError ? (
              <p role="alert" className="text-sm text-danger-700">
                {enrollError}
              </p>
            ) : null}
            {enrollNote ? (
              <p role="status" className="text-sm text-success-700">
                {enrollNote}
              </p>
            ) : null}
          </div>
        ) : null}

        {personId && voiceprints && voiceprints.length > 0 ? (
          <div className="space-y-1">
            {latest ? (
              <p className="case-meta">
                Newest sample {sampleDate(latest.print.created_at)} ·{" "}
                {latest.current ? "from this episode" : "from another episode"}
              </p>
            ) : null}
            <p className="text-sm text-fg-muted">
              {voiceprints.length === 1
                ? "1 sample on file"
                : `${voiceprints.length} samples on file`}
              {latest?.current
                ? " · this episode is enrolled."
                : " · the show-scoped sample satisfies the voice gate; enrolling this episode is optional."}
            </p>
          </div>
        ) : null}
      </div>
    </div>
  );
}
