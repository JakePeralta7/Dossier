import { http, HttpResponse } from 'msw';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, api, isProxiesPreparingBody } from './client';
import { EPISODE_ID, SEASON_ID, SHOW_ID, makeSeason } from '../test/fixtures';
import { server, useFetchFormDataSerializer } from '../test/server';

describe('api.readyz', () => {
  it('returns the ok payload from the root /readyz path', async () => {
    server.use(
      http.get('/readyz', () =>
        HttpResponse.json({
          status: 'ok',
          checks: { database: 'ok', valkey: 'ok' },
        }),
      ),
    );

    await expect(api.readyz()).resolves.toEqual({
      status: 'ok',
      checks: { database: 'ok', valkey: 'ok' },
    });
  });

  it('returns the degraded checks body instead of throwing on 503', async () => {
    server.use(
      http.get('/readyz', () =>
        HttpResponse.json(
          {
            status: 'degraded',
            checks: { database: 'ok', valkey: 'unavailable' },
          },
          { status: 503 },
        ),
      ),
    );

    await expect(api.readyz()).resolves.toEqual({
      status: 'degraded',
      checks: { database: 'ok', valkey: 'unavailable' },
    });
  });

  it('rejects when the 503 body carries no checks', async () => {
    server.use(
      http.get('/readyz', () =>
        HttpResponse.json({ setup_complete: false }, { status: 503 }),
      ),
    );

    await expect(api.readyz()).rejects.toThrow();
  });
});

describe('api.createEditSession', () => {
  it('posts to the episode edit session path and returns the session', async () => {
    let path = '';
    const session = {
      token: 'tok',
      expires_at: '2026-01-02T00:00:00Z',
      base_revision: 3,
      project: { url: '/api/episodes/e/edit/project?browser=1', etag: '"rev-3"' },
      media: [],
      resources: [],
    };
    server.use(
      http.post('/api/episodes/:id/edit/session', ({ request }) => {
        path = new URL(request.url).pathname;
        return HttpResponse.json(session);
      }),
    );

    await expect(api.createEditSession(EPISODE_ID)).resolves.toEqual(session);
    expect(path).toBe(`/api/episodes/${EPISODE_ID}/edit/session`);
  });

  it('rejects with a readable ProxiesPreparing body on 409', async () => {
    const body = {
      code: 'ProxiesPreparing',
      detail: 'Browser proxies are being prepared.',
      job_id: '12345678-1234-4234-8234-123456789abc',
      retry_after_s: 5,
    };
    server.use(
      http.post('/api/episodes/:id/edit/session', () => HttpResponse.json(body, { status: 409 })),
    );

    const error = await api.createEditSession(EPISODE_ID).catch((err: unknown) => err);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(409);
    expect(isProxiesPreparingBody((error as ApiError).body)).toBe(true);
    expect(((error as ApiError).body as { retry_after_s: number }).retry_after_s).toBe(5);
  });

  it('does not treat other bodies as ProxiesPreparing', () => {
    expect(isProxiesPreparingBody({ code: 'SomethingElse', job_id: 'x', retry_after_s: 5 })).toBe(
      false,
    );
    expect(isProxiesPreparingBody(null)).toBe(false);
    expect(isProxiesPreparingBody({ code: 'ProxiesPreparing' })).toBe(false);
  });
});

describe('api.splitCluster', () => {
  it('posts turn ids without a new cluster when none is given', async () => {
    let path = '';
    let body: unknown = null;
    server.use(
      http.post(
        '/api/episodes/:id/matches/:cluster/split',
        async ({ request }) => {
          path = new URL(request.url).pathname;
          body = await request.json();
          return HttpResponse.json({ cluster: 'SPEAKER_00:s1', moved: 2 });
        },
      ),
    );

    const result = await api.splitCluster(EPISODE_ID, 'SPEAKER_00', [
      'turn-a',
      'turn-b',
    ]);

    expect(result).toEqual({ cluster: 'SPEAKER_00:s1', moved: 2 });
    expect(path).toBe(
      `/api/episodes/${EPISODE_ID}/matches/SPEAKER_00/split`,
    );
    expect(body).toEqual({ turn_ids: ['turn-a', 'turn-b'] });
  });

  it('trims and sends an explicit new cluster name', async () => {
    let body: unknown = null;
    server.use(
      http.post(
        '/api/episodes/:id/matches/:cluster/split',
        async ({ request }) => {
          body = await request.json();
          return HttpResponse.json({ cluster: 'SPEAKER_00:guest', moved: 1 });
        },
      ),
    );

    const result = await api.splitCluster(
      EPISODE_ID,
      'SPEAKER_00',
      ['turn-a'],
      '  SPEAKER_00:guest  ',
    );

    expect(result).toEqual({ cluster: 'SPEAKER_00:guest', moved: 1 });
    expect(body).toEqual({
      turn_ids: ['turn-a'],
      new_cluster: 'SPEAKER_00:guest',
    });
  });

  it('encodes the source cluster in the path', async () => {
    let path = '';
    server.use(
      http.post('/api/episodes/:id/matches/:cluster/split', ({ request }) => {
        path = new URL(request.url).pathname;
        return HttpResponse.json({ cluster: 'SPEAKER_00:s1:s1', moved: 1 });
      }),
    );

    await api.splitCluster(EPISODE_ID, 'SPEAKER_00:s1', ['turn-a']);

    expect(path).toBe(
      `/api/episodes/${EPISODE_ID}/matches/${encodeURIComponent('SPEAKER_00:s1')}/split`,
    );
  });
});

describe('api.deleteEpisode', () => {
  it('sends DELETE to the episode path and resolves on 204', async () => {
    let method = '';
    let path = '';
    server.use(
      http.delete('/api/episodes/:id', ({ request }) => {
        method = request.method;
        path = new URL(request.url).pathname;
        return new HttpResponse(null, { status: 204 });
      }),
    );

    await expect(api.deleteEpisode(EPISODE_ID)).resolves.toBeNull();
    expect(method).toBe('DELETE');
    expect(path).toBe(`/api/episodes/${EPISODE_ID}`);
  });

  it('rejects with the API error message on failure', async () => {
    server.use(
      http.delete('/api/episodes/:id', () =>
        HttpResponse.json(
          { code: 'StorageError', detail: 'object storage is unavailable' },
          { status: 500 },
        ),
      ),
    );

    const error = await api.deleteEpisode(EPISODE_ID).catch((err: unknown) => err);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(500);
    expect((error as Error).message).toBe('object storage is unavailable');
  });
});

describe('api seasons', () => {
  it('lists seasons for a show', async () => {
    const season = makeSeason({ name: 'Season 7', episode_count: 3 });
    let path = '';
    server.use(
      http.get('/api/shows/:showId/seasons', ({ request }) => {
        path = new URL(request.url).pathname;
        return HttpResponse.json([season]);
      }),
    );
    await expect(api.listSeasons(SHOW_ID)).resolves.toEqual([season]);
    expect(path).toBe(`/api/shows/${SHOW_ID}/seasons`);
  });

  it('creates and renames a season with a name body', async () => {
    const season = makeSeason({ name: 'Season 7' });
    const bodies: unknown[] = [];
    server.use(
      http.post('/api/shows/:showId/seasons', async ({ request }) => {
        bodies.push(await request.json());
        return HttpResponse.json(season, { status: 201 });
      }),
      http.patch('/api/shows/:showId/seasons/:seasonId', async ({ request }) => {
        bodies.push(await request.json());
        return HttpResponse.json(season);
      }),
    );
    await expect(api.createSeason(SHOW_ID, 'Season 7')).resolves.toEqual(season);
    await expect(api.renameSeason(SHOW_ID, SEASON_ID, 'Season 8')).resolves.toEqual(season);
    expect(bodies).toEqual([{ name: 'Season 7' }, { name: 'Season 8' }]);
  });

  it('deletes a season', async () => {
    let method = '';
    let path = '';
    server.use(
      http.delete('/api/shows/:showId/seasons/:seasonId', ({ request }) => {
        method = request.method;
        path = new URL(request.url).pathname;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    await expect(api.deleteSeason(SHOW_ID, SEASON_ID)).resolves.toBeNull();
    expect(method).toBe('DELETE');
    expect(path).toBe(`/api/shows/${SHOW_ID}/seasons/${SEASON_ID}`);
  });

  it('assigns a season and unassigns with null', async () => {
    const bodies: unknown[] = [];
    server.use(
      http.patch('/api/episodes/:id/season', async ({ request }) => {
        bodies.push(await request.json());
        return HttpResponse.json({ id: EPISODE_ID });
      }),
    );
    await api.assignSeason(EPISODE_ID, SEASON_ID);
    await api.assignSeason(EPISODE_ID, null);
    expect(bodies).toEqual([{ season_id: SEASON_ID }, { season_id: null }]);
  });

  it('sends season_id on episode upload', async () => {
    // jsdom FormData is not serializable by Node fetch (see test/server).
    useFetchFormDataSerializer();
    try {
      let seasonId: FormDataEntryValue | null = null;
      server.use(
        http.post('/api/shows/:showId/episodes/upload', async ({ request }) => {
          const rawBody = await request.text();
          seasonId = /name="season_id"\r\n\r\n([^\r\n]+)/.exec(rawBody)?.[1] ?? null;
          return HttpResponse.json({ id: EPISODE_ID });
        }),
      );
      await api.uploadEpisode(SHOW_ID, {
        seasonId: SEASON_ID,
        files: [new File(['x'], 'ep.wav')],
        paths: ['ep.wav'],
      });
      expect(seasonId).toBe(SEASON_ID);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
