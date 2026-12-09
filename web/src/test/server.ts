import { setupServer } from 'msw/node';

/**
 * Shared MSW server. Tests register handlers with `server.use(...)`; the setup
 * file fails a test that reaches an unhandled request, so no test can quietly
 * hit the real network.
 */
export const server = setupServer();
