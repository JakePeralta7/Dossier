import { useEffect, useState } from "react";

/**
 * Whether a loading affordance should be visible yet: true only after
 * the loading flag has held continuously for the delay. Fast loads never
 * flash a spinner; slow ones get the shared Loading treatment
 * (role=status, aria-busy, "Loading Xs..." text). Hiding is immediate
 * when loading ends.
 */
export function useDelayedLoading(loading: boolean, delayMs = 200): boolean {
  const [delayed, setDelayed] = useState(false);

  useEffect(() => {
    if (!loading) {
      setDelayed(false);
      return undefined;
    }
    const timer = window.setTimeout(() => setDelayed(true), delayMs);
    return () => window.clearTimeout(timer);
  }, [loading, delayMs]);

  return loading && delayed;
}
