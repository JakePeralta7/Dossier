import { useQueryClient } from "@tanstack/react-query";
import { Alert, Button } from "@ui";
import { useState } from "react";
import { api } from "../api/client";
import { errorText } from "../api/errors";
import { QUERY_KEYS } from "../api/query-keys";
import type { SetupStatus } from "../api/types";
import { ModelsProgress, modelsErrorText, modelsStateOf } from "./settingsShared";
import { useModelDownload } from "./useModelDownload";

export function ModelArtifacts({
  status,
  onStatus,
}: {
  status: SetupStatus;
  onStatus: (next: SetupStatus) => void;
}) {
  const queryClient = useQueryClient();
  const [directError, setDirectError] = useState<string | null>(null);
  const { requesting, runRequest } = useModelDownload({
    status,
    onStatus,
    queryKey: QUERY_KEYS.setup.s3(),
    queryFn: (signal) => api.s3Settings(signal),
    request: () => api.downloadModels(),
    onRequestStart: () => setDirectError(null),
    onRequestSuccess: (result) => {
      queryClient.setQueryData<SetupStatus>(QUERY_KEYS.setup.s3(), result);
    },
    onRequestError: (err) => {
      setDirectError(errorText(err, "The model download could not be started."));
    },
  });

  const modelsState = modelsStateOf(status);
  const downloading = modelsState === "downloading" || requesting;
  const complete = modelsState === "complete";
  const partial = modelsState === "partial";
  const failed = modelsState === "failed";
  const errorToShow = failed ? modelsErrorText(status) : directError;
  const artifactCount =
    (status.models_total ?? 0) > 0 ? status.models_total : (status.models_done ?? 0);

  const startDownload = async () => {
    await runRequest();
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
