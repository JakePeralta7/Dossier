import { createQueryClient } from "@jakeperalta7/ui-components/lib/query-client";

/**
 * Single module-level client shared by the app root provider. Fleet defaults
 * (staleTime, focus refetch, retry policy, no mutation retry) come from
 * ui-components' `createQueryClient`; Dossier has no global override today.
 */
export const queryClient = createQueryClient();
