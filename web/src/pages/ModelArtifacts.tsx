import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, Button } from "@ui";
import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { errorText } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import type { SetupStatus } from "../api/types";
import { MODELS_POLL_MS, ModelsProgress, modelsErrorText, modelsStateOf } from "./settingsShared";

export function ModelArtifacts({
  status,
  onStatus,
}: {
  status: SetupStatus;
  onStatus: (next: SetupStatus) => void;
}) {
  const queryClient = useQueryClient();
  const [requesting, setRequesting] = useState(false);
  const [polling, setPolling] = useState(false);
  const [directError, setDirectError] = useState<string | null>(null);
  const requestingRef = useRef(false);
  const latestRef = useRef<SetupStatus>(status);
  const downloadMut = useMutation({ mutationFn: () => api.downloadModels() });

  const modelsState = modelsStateOf(status);
  const downloading = modelsState === "downloading" || requesting;
  const complete = modelsState === "complete";
  const partial = modelsState === "partial";
  const failed = modelsState === "failed";
  const shouldPoll = polling || modelsState === "downloading";
  const errorToShow = failed ? modelsErrorText(status) : directError;
  const artifactCount =
    (status.models_total ?? 0) > 0 ? status.models_total : (status.models_done ?? 0);

  const pollQuery = useQuery({
    queryKey: QUERY_KEYS.setup.s3(),
    queryFn: ({ signal }) => api.s3Settings(signal),
    enabled: shouldPoll,
    refetchInterval: shouldPoll ? MODELS_POLL_MS : false,
  });
  const syncedRef = useRef<SetupStatus | null>(null);
  useEffect(() => {
    const next = pollQuery.data;
    if (!next || syncedRef.current === next) return;
    syncedRef.current = next;
    latestRef.current = next;
    onStatus(next);
    if (
      next.models_state === "complete" ||
      next.models_state === "failed" ||
      next.models_state === "partial"
    ) {
      setPolling(false);
    } else if (next.models_state === "not_started" && !requestingRef.current) {
      setPolling(false);
    }
  }, [pollQuery.data, onStatus]);

  const startDownload = async () => {
    requestingRef.current = true;
    setRequesting(true);
    setPolling(true);
    setDirectError(null);
    try {
      const result = await downloadMut.mutateAsync();
      queryClient.setQueryData<SetupStatus>(QUERY_KEYS.setup.s3(), result);
      latestRef.current = result;
      onStatus(result);
      if (
        result.models_state === "complete" ||
        result.models_state === "failed" ||
        result.models_state === "partial"
      ) {
        setPolling(false);
      }
      // Otherwise keep polling s3Settings() until a terminal state.
    } catch (err) {
      // Prefer the polled state: if it already reports failure, its friendly
      // error is shown instead of this rejection.
      if (latestRef.current.models_state !== "failed") {
        setDirectError(errorText(err, "The model download could not be started."));
      }
    } finally {
      requestingRef.current = false;
      setRequesting(false);
    }
  };

  return (
    <div className="mt-4 space-y-3 border-t border-border pt-4">
      <h3 className="text-sm font-medium text-fg">Model artifacts</h3>
      {complete && !downloading ? (
        <p className="text-sm text-fg-muted">{artifactCount} artifacts in bucket</p>
      ) : null}
      {partial && !downloading ? (
        <p className="text-sm text-fg-muted">
          {status.models_done ?? 0} of {status.models_total ?? 0} artifacts in bucket
        </p>
      ) : null}
      {modelsState === "not_started" && !downloading && !directError ? (
        <p className="text-sm text-fg-muted">No model artifacts detected in the bucket yet.</p>
      ) : null}
      {downloading ? <ModelsProgress status={status} /> : null}
      {errorToShow ? (
        <Alert variant="error" role="alert">
          {errorToShow}
        </Alert>
      ) : null}
      {!downloading && !complete ? (
        <div>
          <Button type="button" onClick={() => void startDownload()} loading={requesting}>
            {failed ? "Retry download models" : "Download models"}
          </Button>
        </div>
      ) : null}
    </div>
  );
}
