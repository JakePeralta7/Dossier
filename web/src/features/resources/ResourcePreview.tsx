import { useEffect, useState } from 'react';
import { api } from '../../api/client';
import type { Resource } from '../../api/types';
import { mediaFamily } from './kinds';

type FontState = 'loading' | 'ready' | 'failed';

function FontPreview({ resource, url }: { resource: Resource; url: string }) {
  const family = `dossier-resource-${resource.id}`;
  const [state, setState] = useState<FontState>('loading');

  useEffect(() => {
    setState('loading');
    if (typeof FontFace === 'undefined') {
      setState('failed');
      return;
    }
    const fonts = document.fonts as FontFaceSet | undefined;
    let cancelled = false;
    // Same-origin API URL: CSP's `font-src` must never see a blob: source.
    const face = new FontFace(family, `url("${url}")`);
    face
      .load()
      .then(() => {
        if (cancelled) return;
        fonts?.add(face);
        setState('ready');
      })
      .catch(() => {
        if (!cancelled) setState('failed');
      });
    return () => {
      cancelled = true;
      fonts?.delete(face);
    };
  }, [family, url]);

  return (
    <div className="rounded-md border border-border bg-bg-inset p-3">
      <p
        className="text-2xl leading-relaxed text-fg"
        style={state === 'ready' ? { fontFamily: `"${family}"` } : undefined}
      >
        The quick brown fox · שלום עולם 0123
      </p>
      {state === 'loading' ? (
        <p className="mt-1 text-xs text-fg-faint">Loading font preview…</p>
      ) : state === 'failed' ? (
        <p className="mt-1 text-xs text-fg-faint">
          Preview unavailable; open the file to inspect it.
        </p>
      ) : null}
    </div>
  );
}

/**
 * Inline preview of one resource: fonts through `FontFace`, images, video and
 * audio through their native elements. Everything reads the same-origin file
 * endpoint, so an archived resource previews exactly like an active one.
 */
export function ResourcePreview({ resource }: { resource: Resource }) {
  const url = api.resourceFileUrl(resource.show_id, resource.id);
  const family = mediaFamily(resource.mime);

  if (family === 'font') return <FontPreview resource={resource} url={url} />;
  if (family === 'image') {
    return (
      <img
        src={url}
        alt={`${resource.name} preview`}
        className="max-h-40 w-full rounded-md border border-border object-contain"
      />
    );
  }
  if (family === 'video') {
    return (
      <video
        controls
        src={url}
        poster={api.resourceThumbUrl(resource.show_id, resource.id)}
        className="max-h-40 w-full rounded-md border border-border"
      />
    );
  }
  if (family === 'audio') {
    return <audio controls src={url} className="w-full" />;
  }
  return null;
}
