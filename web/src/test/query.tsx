import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { type RenderOptions, render as rtlRender } from "@testing-library/react";
import { createElement, type ReactElement, type ReactNode } from "react";

/**
 * Test QueryClient: same cache defaults as the app, but retries disabled so
 * error states settle immediately in tests (fleet convention).
 */
export function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { staleTime: 30_000, refetchOnWindowFocus: false, retry: false },
      mutations: { retry: false },
    },
  });
}

export function TestQueryProvider({
  client,
  children,
}: {
  client?: QueryClient;
  children: ReactNode;
}) {
  return (
    <QueryClientProvider client={client ?? createTestQueryClient()}>{children}</QueryClientProvider>
  );
}

/**
 * Drop-in replacement for RTL `render` in tests: wraps the tree in a fresh
 * QueryClientProvider (composing with any caller-supplied wrapper) so
 * migrated pages/components run without a provider in each test file.
 */
export function renderWithQuery(ui: ReactElement, options?: RenderOptions) {
  const client = createTestQueryClient();
  const userWrapper = options?.wrapper;
  const wrapper = ({ children }: { children: ReactNode }) => {
    const inner = userWrapper ? createElement(userWrapper, null, children) : <>{children}</>;
    return <QueryClientProvider client={client}>{inner}</QueryClientProvider>;
  };
  return { client, ...rtlRender(ui, { ...options, wrapper }) };
}
