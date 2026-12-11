import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { FaceGallery } from './FaceGallery';
import { makeSource, makeTrack } from '../../test/fixtures';

describe('FaceGallery', () => {
  it('labels each tile with the friendly face label, never the raw cluster', async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    const source = makeSource({ id: 'source-cam', key: 'cam1' });
    const track = makeTrack({
      id: 'track-1',
      source_id: source.id,
      cluster: 'cam1:c0',
      start_s: 30,
      end_s: 40,
    });
    render(
      <FaceGallery
        tracks={[track]}
        sources={[source]}
        selectedSourceId={source.id}
        onSelect={onSelect}
      />,
    );

    expect(screen.getByText('Face 1')).toBeInTheDocument();
    expect(screen.getByText('0:30–0:40')).toBeInTheDocument();
    expect(screen.queryByText('cam1:c0')).not.toBeInTheDocument();
    expect(screen.queryByText('Unknown speaker')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Face 1/ }));
    expect(onSelect).toHaveBeenCalledWith(track);
  });
});
