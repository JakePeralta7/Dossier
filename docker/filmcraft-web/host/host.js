// Dossier host page for the FilmCraft editor.
//
// Flow: validate ?episode=, POST an edit session, wait for the same-origin
// editor iframe to announce `filmcraft:ready`, import every virtual media and
// resource file, open the translated browser project, and write `filmcraft:save`
// payloads back as new Dossier revisions with If-Match.
//
// The capability token lives in this module's memory only: never in the page
// URL, history, storage or DOM. It appears in a URL only where the wasm fetches
// media/project itself, and in headers for the save PUT.

import {
  collectImports,
  isProjectSave,
  missingMediaCount,
  parseEpisodeId,
  scrubToken,
  withToken,
} from './host-logic.js';

const MAX_PREPARE_WAIT_MS = 10 * 60 * 1000;
const READY_TIMEOUT_MS = 2 * 60 * 1000;

const elements = {
  iframe: document.getElementById('editor'),
  status: document.getElementById('status'),
  error: document.getElementById('error'),
  reopen: document.getElementById('reopen'),
};

const state = {
  episodeId: null,
  iframeStarted: false,
  iframeReady: false,
  readyPromise: null,
  readyResolve: null,
  readyReject: null,
  session: null,
  // Capability and base are per session; the save path captures them when a
  // save message arrives, so a queued save can never be written under a newer
  // session's base revision.
  token: null,
  baseRevision: 0,
  dirty: false,
  stale: false,
  generation: 0,
  saveChain: Promise.resolve(),
};

// ------------------------------------------------------------------- chrome

function setStatus(text) {
  elements.status.textContent = text;
}

function showError(text) {
  elements.error.textContent = scrubToken(text);
  elements.error.hidden = false;
}

function clearError() {
  elements.error.textContent = '';
  elements.error.hidden = true;
}

function showReopen() {
  elements.reopen.hidden = false;
}

function hideReopen() {
  elements.reopen.hidden = true;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// --------------------------------------------------------------- API calls

async function readError(response) {
  let detail = '';
  try {
    const body = await response.json();
    if (body && typeof body.detail === 'string') detail = body.detail;
    else if (body && typeof body.code === 'string') detail = body.code;
  } catch {
    // Not the JSON envelope; the status line is all we have.
  }
  const suffix = detail ? `: ${detail}` : '';
  return `${response.status} ${response.statusText}${suffix}`;
}

/**
 * POST the session, retrying the documented ProxiesPreparing 409 for a bounded
 * time. A proxy encode can take minutes, so the bound is generous but finite:
 * the operator is told to reload instead of waiting forever.
 */
async function createSession() {
  const started = Date.now();
  for (;;) {
    const response = await fetch(
      `/api/episodes/${encodeURIComponent(state.episodeId)}/edit/session`,
      { method: 'POST' },
    );
    if (response.ok) return await response.json();
    if (response.status === 409) {
      const body = await response.json().catch(() => null);
      if (body && body.code === 'ProxiesPreparing') {
        const waitS = Math.max(1, Number(body.retry_after_s) || 5);
        if (Date.now() - started + waitS * 1000 > MAX_PREPARE_WAIT_MS) {
          throw new Error(
            'The browser proxies are still being prepared - reload this page to retry.',
          );
        }
        setStatus(
          `Preparing browser proxies (job ${String(body.job_id || '').slice(0, 8)}): retrying in ${waitS}s…`,
        );
        await sleep(waitS * 1000);
        continue;
      }
      const detail = body && body.detail ? `: ${body.detail}` : '';
      throw new Error(`The editor session is not ready (409)${detail}`);
    }
    throw new Error(await readError(response));
  }
}

// ---------------------------------------------------------------- iframe

function ensureIframe() {
  if (state.iframeStarted) return;
  state.iframeStarted = true;
  elements.iframe.src = '/editor/?host=parent';
}

function waitForReady() {
  if (state.iframeReady) return Promise.resolve();
  if (!state.readyPromise) {
    state.readyPromise = new Promise((resolve, reject) => {
      state.readyResolve = resolve;
      setTimeout(
        () => reject(new Error('The editor did not become ready in time.')),
        READY_TIMEOUT_MS,
      );
    });
  }
  return state.readyPromise;
}

function editorApi() {
  const frameWindow = elements.iframe.contentWindow;
  const api = frameWindow && frameWindow.filmcraft;
  if (!api || typeof api.importUrl !== 'function' || typeof api.openProject !== 'function') {
    throw new Error('The editor did not expose its file API.');
  }
  return api;
}

// ------------------------------------------------------------- editor flow

async function importVirtualFiles(generation) {
  const api = editorApi();
  const { imports, conflicts, invalid } = collectImports(state.session);
  if (invalid > 0) {
    showError(
      `The session listed ${invalid} file(s) without a name or URL; they were skipped.`,
    );
  }
  if (conflicts.length > 0) {
    setStatus(`Warning: duplicate virtual file names: ${conflicts.join(', ')}`);
  }
  for (let index = 0; index < imports.length; index += 1) {
    if (generation !== state.generation) return;
    const item = imports[index];
    setStatus(`Importing ${item.source} ${index + 1}/${imports.length}: ${item.name}…`);
    let result;
    try {
      result = await api.importUrl(withToken(item.url, state.token), item.name);
    } catch (error) {
      throw new Error(
        `Importing ${item.name} failed: ${scrubToken((error && error.message) || error)}`,
      );
    }
    if (result && Array.isArray(result.errors) && result.errors.length > 0) {
      throw new Error(`Importing ${item.name} failed: ${scrubToken(result.errors.join('; '))}`);
    }
    const expected = `/files/${item.name}`;
    if (result && Array.isArray(result.paths) && !result.paths.includes(expected)) {
      throw new Error(
        `Importing ${item.name} landed at ${result.paths.join(', ') || 'nothing'}, expected ${expected}.`,
      );
    }
  }
}

async function openBrowserProject(generation) {
  const api = editorApi();
  const url = withToken(state.session.project.url, state.token);
  setStatus('Opening the project…');
  const result = await api.openProject(url);
  if (generation !== state.generation) return;
  const missing = missingMediaCount(result);
  if (missing > 0) {
    showError(
      `The project opened with ${missing} missing media file(s); the session may not cover every clip in it.`,
    );
  }
}

/** Open a fresh session, (re)import every virtual file and reopen the head. */
async function startFlow() {
  const generation = (state.generation += 1);
  state.stale = false;
  hideReopen();
  clearError();
  setStatus('Opening a session…');

  const session = await createSession();
  if (generation !== state.generation) return;
  state.session = session;
  state.token = session.token;
  state.baseRevision = session.base_revision;

  ensureIframe();
  setStatus('Waiting for the editor…');
  await waitForReady();
  if (generation !== state.generation) return;

  await importVirtualFiles(generation);
  if (generation !== state.generation) return;

  await openBrowserProject(generation);
  if (generation !== state.generation) return;

  setStatus('Editing. Save writes a new Dossier revision.');
}

function flowFailed(error) {
  setStatus('Stopped');
  showReopen();
  showError((error && error.message) || String(error));
}

// ------------------------------------------------------------------- saves

function downloadSave(payload) {
  const blob = new Blob([payload.bytes], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = payload.name || 'filmcraft-download';
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
  setStatus(`Downloaded ${payload.name || 'export'}.`);
}

async function handleSave(payload) {
  if (!isProjectSave(payload.name, payload.bytes)) {
    downloadSave(payload);
    return;
  }
  if (!payload.projectUrl || !payload.token || !payload.baseRevision) {
    showError('The editor is not attached to a Dossier session - reopen this page.');
    return;
  }
  if (state.stale) {
    showError('This session is stale - reopen before saving.');
    return;
  }

  setStatus(`Saving ${payload.name} as a new revision…`);
  let response;
  try {
    response = await fetch(payload.projectUrl, {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/octet-stream',
        'If-Match': `"rev-${payload.baseRevision}"`,
        'X-Dossier-Edit-Token': payload.token,
      },
      body: payload.bytes,
    });
  } catch (error) {
    showError(`Save failed: ${scrubToken((error && error.message) || error)}`);
    return;
  }

  if (response.ok) {
    const saved = await response.json().catch(() => null);
    const revision = saved && typeof saved.revision === 'number' ? `r${saved.revision}` : 'the new head';
    // The session's base is now behind the head by design. Re-importing into
    // the running editor would only duplicate the virtual files ("logo (2).png"),
    // so the operator reloads into a fresh editor and a fresh session instead.
    state.stale = true;
    showReopen();
    setStatus(`Saved ${revision}. Reopen loads the new head.`);
    return;
  }

  if (response.status === 409) {
    state.stale = true;
    setStatus('Save rejected');
    showReopen();
    showError('Saved elsewhere - reopen to load the new head. Nothing was written.');
    return;
  }
  if (response.status === 401) {
    state.stale = true;
    setStatus('Session expired');
    showReopen();
    showError('The editor session expired - reopen.');
    return;
  }
  if (response.status === 413) {
    setStatus('Save failed');
    showError('The project is too large to save (413).');
    return;
  }
  if (response.status === 422) {
    setStatus('Save failed');
    showError(`The project was rejected (422): ${await readError(response)}`);
    return;
  }
  setStatus('Save failed');
  showError(`Save failed: ${await readError(response)}`);
}

function enqueueSave(data) {
  const bytes = data.bytes;
  const hasBytes = bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes);
  if (!hasBytes) {
    setStatus('Save failed');
    showError('The editor sent a save without file bytes; nothing was written.');
    return;
  }
  const payload = {
    name: typeof data.name === 'string' ? data.name : '',
    bytes,
    baseRevision: state.baseRevision,
    token: state.token,
    projectUrl: state.session ? state.session.project.url : null,
  };
  state.saveChain = state.saveChain
    .then(() => handleSave(payload))
    .catch((error) => {
      setStatus('Stopped');
      showError((error && error.message) || String(error));
    });
}

// ---------------------------------------------------------------- messages

window.addEventListener('message', (event) => {
  // Only the iframe this page created, on this page's own origin, is heard.
  if (event.origin !== window.location.origin) return;
  if (!elements.iframe.contentWindow || event.source !== elements.iframe.contentWindow) return;
  const data = event.data;
  if (!data || typeof data.type !== 'string') return;

  switch (data.type) {
    case 'filmcraft:ready':
      state.iframeReady = true;
      if (state.readyResolve) state.readyResolve();
      break;
    case 'filmcraft:save':
      enqueueSave(data);
      break;
    case 'filmcraft:dirty':
      state.dirty = Boolean(data.dirty);
      break;
    case 'filmcraft:failed':
      setStatus('The editor failed');
      showError(`The editor failed: ${data.error || 'unknown error'}`);
      break;
    default:
      break;
  }
});

window.addEventListener('beforeunload', (event) => {
  if (!state.dirty) return;
  event.preventDefault();
  event.returnValue = '';
});

// -------------------------------------------------------------------- start

function main() {
  const parsed = parseEpisodeId(window.location.search);
  if (parsed.error) {
    setStatus('Cannot start');
    showError(parsed.error);
    return;
  }
  state.episodeId = parsed.id;
  document.title = `Dossier editor - ${parsed.id.slice(0, 8)}`;
  elements.reopen.addEventListener('click', () => {
    // A fresh editor instance and a fresh session: the old token is never
    // reused and the virtual file table starts empty, so names stay exact.
    window.location.reload();
  });
  startFlow().catch(flowFailed);
}

main();
