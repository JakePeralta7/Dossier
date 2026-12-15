import { QueryClientProvider } from "@tanstack/react-query";
import { ReactRouterUiProvider } from "@ui/adapters/react-router";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import { queryClient } from "./api/query-client";
import { installVitePreloadErrorHandler } from "./preloadError";
import "./globals.css";

const root = document.getElementById("root");
if (!root) {
  throw new Error("Root element not found");
}

// Reload once on a stale-chunk preload error after a deploy (guarded
// against reload loops; see preloadError.ts).
installVitePreloadErrorHandler();

createRoot(root).render(
  <StrictMode>
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <QueryClientProvider client={queryClient}>
        <ReactRouterUiProvider>
          <App />
        </ReactRouterUiProvider>
      </QueryClientProvider>
    </BrowserRouter>
  </StrictMode>,
);
