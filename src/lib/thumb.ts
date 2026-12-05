import { mediaById, previewFor, type MediaKind } from '../content/media';
import type { CatalogItem } from './catalog';

export interface WorkThumb {
  src: string;
  kind: MediaKind;
  position?: string;
  videoSrc?: string;
}

const previewVideoSlots: Record<string, string> = {
  'devanagari-tokenizer': 'tokenizer-teaser',
  'danta-med': 'danta-flow-teaser',
};

/** Linked-page preview first; looped video when the product page publishes one; else the first real figure. */
export function thumbForItem(item: Pick<CatalogItem, 'slug' | 'frames'>): WorkThumb | undefined {
  const videoId = previewVideoSlots[item.slug];
  if (videoId) {
    const clip = mediaById(videoId);
    if (clip.src) {
      return {
        src: clip.poster ?? clip.src,
        kind: 'video',
        videoSrc: clip.src,
      };
    }
  }
  const preview = previewFor(item.slug);
  if (preview) return { src: preview.src, kind: preview.kind };
  for (const frame of item.frames) {
    const slot = mediaById(frame.id);
    if (slot.src && !slot.brand) return { src: slot.src, kind: slot.kind, position: slot.position };
  }
  return undefined;
}