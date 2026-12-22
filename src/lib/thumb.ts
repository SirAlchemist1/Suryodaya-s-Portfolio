import { withBase } from '../data/nav';
import { mediaById, previewFor, type MediaKind } from '../content/media';
import type { CatalogItem } from './catalog';

const asset = (src: string) => withBase(src);

export interface WorkThumb {
  src?: string;
  kind: MediaKind;
  position?: string;
  videoSrc?: string;
  /** Animated stand-in. `src` stays the still, for reduced motion and link previews. */
  gifSrc?: string;
  /** Registered figure with no file yet: render the empty MediaSlot pattern in list thumbs. */
  empty?: { alt: string };
}

const previewVideoSlots: Record<string, string> = {
  vista: 'vista-teaser',
  'ancoda-atlas': 'atlas-teaser',
  'trajectory-survey': 'trajectory-teaser',
  'edge-tail-latency': 'edge-teaser',
  'ai-public-service-nepal': 'policy-teaser',
  'devanagari-tokenizer': 'tokenizer-teaser',
  'danta-med': 'danta-teaser',
  'parichaya-ai': 'parichaya-teaser',
};

/** Linked-page preview first; looped video when the product page publishes one; else the first real figure. */
export function thumbForItem(item: Pick<CatalogItem, 'slug' | 'frames'>): WorkThumb | undefined {
  const videoId = previewVideoSlots[item.slug];
  if (videoId) {
    const clip = mediaById(videoId);
    if (clip.src) {
      return {
        src: asset(clip.poster ?? clip.src),
        kind: 'video',
        videoSrc: asset(clip.loop ?? clip.src),
      };
    }
  }
  const preview = previewFor(item.slug);
  if (preview) {
    const motion = item.frames
      .map((frame) => mediaById(frame.id))
      .find((slot) => slot.poster === preview.src && slot.src?.endsWith('.gif'));
    return {
      src: asset(preview.src),
      kind: preview.kind,
      ...(motion?.src ? { gifSrc: asset(motion.src) } : {}),
    };
  }
  for (const frame of item.frames) {
    const slot = mediaById(frame.id);
    if (slot.src && !slot.brand) return { src: asset(slot.src), kind: slot.kind, position: slot.position };
  }
  for (const frame of item.frames) {
    const slot = mediaById(frame.id);
    if (!slot.brand && !slot.src) return { kind: slot.kind, empty: { alt: slot.alt } };
  }
  return undefined;
}