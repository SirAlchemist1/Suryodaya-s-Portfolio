export type MediaKind = 'image' | 'video' | 'figure' | 'logo' | 'headshot';
export type Aspect = '16/9' | '4/3' | '3/4' | '1/1' | '9/19.5' | '3/2' | '4/5' | '16/10' | '2/1';

export interface MediaDef {
  id: string;
  kind: MediaKind;
  aspect: Aspect;
  label: string;
  alt: string;
  /** Drop path shown in the empty slot. */
  path: string;
  src?: string;
  poster?: string;
  caption?: string;
}

/**
 * Slot registry. `src` stays empty until a real file is in the repo.
 * The two VISTA figures from an earlier working copy are not in this clone.
 */
export const media: MediaDef[] = [
  { id: 'headshot', kind: 'headshot', aspect: '4/5', label: 'headshot', alt: 'Portrait of Suryodaya Bikram Shahi', path: '/public/media/headshot/headshot.jpg' },
  { id: 'vista-teaser', kind: 'video', aspect: '16/9', label: 'VISTA teaser', alt: 'VISTA teaser', path: '/public/media/vista/teaser.mp4' },
  { id: 'vista-aria', kind: 'figure', aspect: '4/3', label: 'Aria sensor streams', alt: 'The Project Aria glasses streams used in VISTA: RGB video, left and right SLAM cameras, left and right eye tracking, audio, IMU, temperature, pressure and magnetic field', path: '/public/media/vista/fig-sensors.webp', src: '/media/vista/fig-sensors.webp', caption: 'What the glasses record. Figure from the VISTA paper.' },
  { id: 'vista-overview', kind: 'figure', aspect: '2/1', label: 'VISTA overview', alt: 'VISTA baseline: RGB frames go to a frozen vision encoder, sensor streams go through a sensor-fusion module, and both feed a vision-language model with LoRA that answers the question', path: '/public/media/vista/fig-overview.webp', src: '/media/vista/fig-overview.webp', caption: 'The multisensory baseline, from the VISTA paper. My part was the dataset: recording, consent, face blurring and annotation tooling.' },
  { id: 'tokenizer-fig', kind: 'figure', aspect: '16/9', label: 'segmentation figure', alt: 'Devanagari segmentation figure', path: '/public/media/tokenizer/fig-segmentation.png' },
  { id: 'tokenizer-card', kind: 'figure', aspect: '16/9', label: 'Hugging Face card', alt: 'Tokenizer model card', path: '/public/media/tokenizer/hf-card.png' },
  { id: 'danta-phone', kind: 'image', aspect: '9/19.5', label: 'Danta Med on a phone', alt: 'Danta Med phone screen', path: '/public/media/danta-med/app-phone.png' },
  { id: 'danta-laptop', kind: 'image', aspect: '16/10', label: 'Danta Med notes', alt: 'Danta Med notes on a laptop', path: '/public/media/danta-med/notes-laptop.png' },
  { id: 'danta-demo', kind: 'video', aspect: '16/9', label: 'Danta Med demo', alt: 'De-identified Danta Med demo', path: '/public/media/danta-med/demo.mp4' },
  { id: 'parichaya-laptop', kind: 'image', aspect: '16/10', label: 'Parichaya flow', alt: 'Parichaya AI verification flow', path: '/public/media/parichaya/flow-laptop.png' },
  { id: 'parichaya-phone', kind: 'image', aspect: '9/19.5', label: 'liveness check', alt: 'Parichaya liveness check on a phone', path: '/public/media/parichaya/liveness-phone.png' },
  { id: 'atlas-browser', kind: 'image', aspect: '16/9', label: 'Atlas map', alt: 'Ancoda Atlas map', path: '/public/media/atlas/map-browser.png' },
  { id: 'atlas-phone', kind: 'image', aspect: '9/19.5', label: 'Atlas alerts', alt: 'Ancoda Atlas alerts on a phone', path: '/public/media/atlas/alerts-phone.png' },
  { id: 'tinyace-diagram', kind: 'figure', aspect: '16/9', label: 'TinyACE diagram', alt: 'TinyACE diagram', path: '/public/media/tinyace/diagram.png' },
  { id: 'viopose-rig', kind: 'image', aspect: '3/2', label: 'VioPose sync rig', alt: 'VioPose synchronization rig', path: '/public/media/viopose/sync-rig.jpg' },
  { id: 'policy-cover', kind: 'figure', aspect: '3/4', label: 'PRI report cover', alt: 'PRI inception report cover', path: '/public/media/policy/pri-report-cover.png' },
  { id: 'talk-nrb', kind: 'image', aspect: '3/2', label: 'NRB workshop', alt: 'Nepal Rastra Bank workshop', path: '/public/media/talks/nrb-workshop.jpg' },
];

export function mediaById(id: string): MediaDef {
  const found = media.find((slot) => slot.id === id);
  if (!found) throw new Error(`Unknown media slot: ${id}`);
  return found;
}
