import { http, HttpResponse } from 'msw';
import { describe, expect, it } from 'vitest';
import { api } from './client';
import { EPISODE_ID } from '../test/fixtures';
import { server } from '../test/server';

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
