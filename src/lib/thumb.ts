import { mediaById, previewFor, type MediaKind } from '../content/media';
import type { CatalogItem } from './catalog';

export interface WorkThumb {
  src: string;
  kind: MediaKind;
  position?: string;
}

/** Linked-page preview first, then the first real (non-brand) picture registered for the work. */
export function thumbForItem(item: Pick<CatalogItem, 'slug' | 'frames'>): WorkThumb | undefined {
  const preview = previewFor(item.slug);
  if (preview) return { src: preview.src, kind: preview.kind };
  for (const frame of item.frames) {
    const slot = mediaById(frame.id);
    if (slot.src && !slot.brand) return { src: slot.src, kind: slot.kind, position: slot.position };
  }
  return undefined;
}