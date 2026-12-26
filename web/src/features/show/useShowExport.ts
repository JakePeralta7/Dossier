import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../../api/client";
import { errorText } from "../../api/errors";

export interface ShowExport {
  exporting: boolean;
  exportNote: string | null;
  exportToPensieve: () => Promise<void>;
}

/** ShowPage's Pensieve export: one mutation, one busy slot, one status note. */
export function useShowExport(showId: string): ShowExport {
  const [exporting, setExporting] = useState(false);
  const [exportNote, setExportNote] = useState<string | null>(null);
  const exportPensieveMut = useMutation({
    mutationFn: () => api.exportShowPensieve(showId),
  });

  const exportToPensieve = async () => {
    setExportNote(null);
    setExporting(true);
    try {
      await exportPensieveMut.mutateAsync();
      setExportNote("Pensieve export queued.");
    } catch (err) {
      setExportNote(errorText(err, "Export failed."));
    } finally {
      setExporting(false);
    }
  };

  return { exporting, exportNote, exportToPensieve };
}
