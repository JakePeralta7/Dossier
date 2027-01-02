import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../../api/client";
import { errorText } from "../../api/errors";

export interface ShowExport {
  exporting: boolean;
  exportNote: string | null;
  exportRosterBundle: () => Promise<void>;
}

/** ShowPage roster export bundle: one mutation, one busy slot, one status note. */
export function useShowExport(showId: string): ShowExport {
  const [exporting, setExporting] = useState(false);
  const [exportNote, setExportNote] = useState<string | null>(null);
  const exportRosterBundleMut = useMutation({
    mutationFn: () => api.exportShowRosterBundle(showId),
  });

  const exportRosterBundle = async () => {
    setExportNote(null);
    setExporting(true);
    try {
      await exportRosterBundleMut.mutateAsync();
      setExportNote("Roster export bundle queued.");
    } catch (err) {
      setExportNote(errorText(err, "Export failed."));
    } finally {
      setExporting(false);
    }
  };

  return { exporting, exportNote, exportRosterBundle };
}
