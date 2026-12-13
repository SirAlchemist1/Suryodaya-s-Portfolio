export type MediaKind = 'image' | 'video' | 'figure' | 'logo' | 'headshot';
export type Aspect = '16/9' | '4/3' | '3/4' | '1/1' | '9/19.5' | '3/2' | '4/5' | '16/10' | '2/1' | '5/3' | '19/10' | '2/3' | '45/16';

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
  /** A logo or wordmark rather than a picture of the work: shown whole, never as a project figure. */
  brand?: boolean;
  /** object-position for cropped thumbnails, e.g. 'center 20%'. */
  position?: string;
}

/**
 * Slot registry. `src` stays empty until a real file is in the repo.
 * The two VISTA figures from an earlier working copy are not in this clone.
 */
export const media: MediaDef[] = [
  { id: 'vista-hands', kind: 'image', aspect: '3/2', label: 'Aria glasses', alt: 'A hand holding a pair of Meta Project Aria research glasses over a laptop keyboard', path: '/public/media/wall/aria-in-hand.webp', src: '/media/wall/aria-in-hand.webp', caption: 'The Project Aria glasses I recorded the VISTA sessions with.' },
  { id: 'trajectory-cover', kind: 'figure', aspect: '16/10', label: 'US-101 trajectories', alt: 'Animated overhead view of vehicles on a freeway. Four of them leave an ink trail of the path just driven and a green line for a constant-velocity guess of the next two seconds.', path: '/public/media/wall/trajectory-us101.gif', src: '/media/wall/trajectory-us101.gif', poster: '/media/wall/trajectory-us101.jpg', caption: 'US-101 freeway trajectories recorded by FHWA NGSIM. The ink line is the path just driven. The green line is a constant-velocity guess of the next two seconds. U.S. Department of Transportation, CC BY-SA 3.0.' },
  { id: 'trajectory-fig', kind: 'figure', aspect: '5/3', label: 'trajectory figure', alt: 'A street scene with detected vehicles and pedestrians, and diagrams of their possible future paths', path: '/public/media/wall/trajectory-figure.webp', src: '/media/wall/trajectory-figure.webp', caption: 'Trajectory prediction: from a street scene to the paths each road user might take next.' },
  { id: 'danta-deck-poster', kind: 'image', aspect: '16/9', label: 'Danta Med deck', alt: 'Slide 08 from the Danta Med deck: live demo', path: '/public/media/danta-med/danta-deck-poster.jpg', src: '/media/danta-med/danta-deck-poster.jpg', caption: 'Slide 08 · LIVE DEMO. Full interactive deck on the Danta Med page.' },
  { id: 'danta-promo', kind: 'image', aspect: '19/10', label: 'Danta Med', alt: 'The Danta Med preview published on danta-med.ancodalabs.com: the app on a phone beside an illustrated doctor', path: '/public/media/previews/danta.jpg', src: '/media/previews/danta.jpg' },
  { id: 'danta-teaser', kind: 'video', aspect: '16/10', label: 'Danta Med launch preview', alt: 'A doctor\'s handwritten note writes on; a pen strikes Less writing and rings More listening; Danta records in Nepali and writes the consult note', path: '/public/media/danta-med/danta-launch-teaser.mp4', src: '/media/danta-med/danta-launch-teaser.mp4', poster: '/media/danta-med/danta-launch-poster.jpg', caption: 'Muted preview of the Danta Med launch film.' },
  { id: 'danta-launch', kind: 'video', aspect: '16/9', label: 'Danta Med launch film', alt: 'Editorial launch film: a doctor\'s handwriting, Less writing, More listening, speak in Nepali, Danta writes the note, the doctor signs', path: '/public/media/danta-med/danta-launch.mp4', src: '/media/danta-med/danta-launch.mp4', poster: '/media/danta-med/danta-launch-poster.jpg', caption: 'Danta Med launch film, 15 s.' },
  { id: 'parichaya-kyc-teaser', kind: 'video', aspect: '16/9', label: 'Parichaya KYC flow', alt: 'KYC verification flow video from parichaya-ai.ancodalabs.com', path: '/public/media/parichaya/kyc-flow.mp4', src: '/media/parichaya/kyc-flow.mp4', poster: '/media/parichaya/kyc-flow-poster.jpg', caption: 'From parichaya-ai.ancodalabs.com/videos/kyc-flow.mp4.' },
  { id: 'parichaya-teaser', kind: 'video', aspect: '16/10', label: 'Parichaya AI launch preview', alt: 'Kinetic type: Introducing Parichaya AI; it reads all five Nepali IDs; four checks, none skipped; two payment providers use it', path: '/public/media/parichaya/parichaya-launch-teaser.mp4', src: '/media/parichaya/parichaya-launch-teaser.mp4', poster: '/media/parichaya/parichaya-launch-poster.jpg', caption: 'Muted preview of the Parichaya AI launch film. ID cards are samples.' },
  { id: 'parichaya-launch', kind: 'video', aspect: '16/9', label: 'Parichaya AI launch film', alt: 'Kinetic type launch film: all five Nepali IDs, four checks (read the card, dual liveness, forensic pass, face search), built for banks, wallets and insurers', path: '/public/media/parichaya/parichaya-launch.mp4', src: '/media/parichaya/parichaya-launch.mp4', poster: '/media/parichaya/parichaya-launch-poster.jpg', caption: 'Parichaya AI launch film, 15 s. ID cards are samples.' },
  { id: 'parichaya-art', kind: 'image', aspect: '2/3', label: 'Parichaya AI', alt: 'The green voxel portrait published on parichaya-ai.ancodalabs.com', path: '/public/media/previews/parichaya.webp', src: '/media/previews/parichaya.webp' },
  { id: 'atlas-cover', kind: 'image', aspect: '1/1', label: 'Ancoda Atlas', alt: 'Ancoda Atlas original wordmark: shield mark, Ancoda, ATLAS, and Nepal\'s Open Source Crisis Intelligence Hub', path: '/public/logos/atlas-original.png', src: '/logos/atlas-original.png', brand: true },
  { id: 'danta-logo', kind: 'logo', aspect: '1/1', label: 'Danta Med', alt: 'Danta Med logo', path: '/public/logos/danta.svg', src: '/logos/danta.svg', brand: true },
  { id: 'parichaya-logo', kind: 'logo', aspect: '1/1', label: 'Parichaya AI', alt: 'Parichaya AI mark', path: '/public/logos/parichaya.svg', src: '/logos/parichaya.svg', brand: true },
  { id: 'ancoda-card', kind: 'image', aspect: '19/10', label: 'Ancoda Labs', alt: 'Ancoda Labs wordmark with the line The future, encoded', path: '/public/media/wall/ancoda.webp', src: '/media/wall/ancoda.webp', brand: true },
  { id: 'headshot', kind: 'headshot', aspect: '3/4', label: 'headshot', alt: 'Portrait of Suryodaya Bikram Shahi', path: '/public/media/headshot/headshot.jpg', src: '/media/wall/headshot.webp' },
  { id: 'vista-teaser', kind: 'video', aspect: '16/9', label: 'VISTA montage', alt: 'VISTA task categories followed by TC07 modalities and annotations', path: '/public/media/vista/vista_tc01_tc10_montage.mp4', src: '/media/vista/vista_tc01_tc10_montage.mp4', poster: '/media/vista/vista_tc01_tc10_montage.jpg', caption: 'Montage from the VISTA project page.' },
  { id: 'vista-aria', kind: 'figure', aspect: '4/3', label: 'Aria sensor streams', alt: 'The Project Aria glasses streams used in VISTA: RGB video, left and right SLAM cameras, left and right eye tracking, audio, IMU, temperature, pressure and magnetic field', path: '/public/media/vista/fig-sensors.webp', src: '/media/vista/fig-sensors.webp', caption: 'What the glasses record. Figure from the VISTA paper.' },
  { id: 'vista-overview', kind: 'figure', aspect: '2/1', label: 'VISTA overview', alt: 'The VISTA pipeline figure from the project page: RGB frames and sensor streams feed a vision-language model that answers a question', path: '/public/media/previews/vista.jpg', src: '/media/previews/vista.jpg', caption: 'The multisensory baseline, from the VISTA project page. My part was the dataset: recording, consent, face blurring and annotation tooling.' },
  { id: 'edge-teaser', kind: 'video', aspect: '16/9', label: 'Mean FPS versus p99', alt: 'Illustration: a frame-latency histogram fills in; the mean looks fast while the p99 crosses a 60 ms budget, then four thread counts are judged by p99', path: '/public/media/edge/tail-latency.mp4', src: '/media/edge/tail-latency.mp4', poster: '/media/edge/tail-latency.jpg', caption: 'An illustration of the argument, not the paper\'s measurements: a detector can look fast on mean FPS and still miss its deadline in the tail.' },
  { id: 'trajectory-teaser', kind: 'video', aspect: '16/10', label: 'Lane change, three futures', alt: 'Illustration: a highlighted car on a four-lane road, its past path in ink and three possible future paths whose weights shift as it changes lane', path: '/public/media/trajectory/lane-change.mp4', src: '/media/trajectory/lane-change.mp4', poster: '/media/trajectory/lane-change.jpg', caption: 'An illustration of the problem the survey covers: from a past path, predict several possible futures and how likely each is. Not drawn from a dataset.' },
  { id: 'atlas-teaser', kind: 'video', aspect: '16/10', label: 'Atlas launch preview', alt: 'A drawn map of Nepal in dots; the river runs down from Rasuwa and the flood corridor lights red through Rasuwa, Nuwakot and Dhading; headline cards and 100+ languages', path: '/public/media/atlas/atlas-launch-teaser.mp4', src: '/media/atlas/atlas-launch-teaser.mp4', poster: '/media/atlas/atlas-launch-poster.jpg', caption: 'Muted preview of the Ancoda Atlas launch film. Nepal\'s border traced from the Survey Department\'s official political map; river and district positions approximate.' },
  { id: 'atlas-launch', kind: 'video', aspect: '16/9', label: 'Atlas launch film', alt: 'Map launch film: 17,000+ people used Atlas during the Bhotekoshi flood; Nepal drawn in dots, the river traced downstream, the desk\'s headline, 100+ languages, What needs attention today?', path: '/public/media/atlas/atlas-launch.mp4', src: '/media/atlas/atlas-launch.mp4', poster: '/media/atlas/atlas-launch-poster.jpg', caption: 'Ancoda Atlas launch film, 15 s. Nepal\'s border traced from the Survey Department\'s official political map; river and district positions approximate.' },
  { id: 'tokenizer-teaser', kind: 'video', aspect: '16/9', label: 'Tokenizer demo', alt: 'Demo video from the Ancoda tokenizer page', path: '/public/media/tokenizer/ancoda-tokenizer.mp4', src: '/media/tokenizer/ancoda-tokenizer.mp4', poster: '/media/tokenizer/ancoda-tokenizer-poster.jpg', caption: 'From ancodalabs.com/videos/ancoda-tokenizer.mp4.' },
  { id: 'tokenizer-fig', kind: 'figure', aspect: '45/16', label: 'protected units', alt: 'Figure from the Ancoda tokenizer essay: स्कूल splits into the protected units स्, कू, and ल', path: '/public/media/previews/tokenizer.svg', src: '/media/previews/tokenizer.svg', caption: 'A protected unit is one Devanagari letter plus its marks. Figure from the Ancoda tokenizer essay.' },
  { id: 'tokenizer-card', kind: 'figure', aspect: '16/9', label: 'Hugging Face card', alt: 'Tokenizer model card', path: '/public/media/tokenizer/hf-card.png' },
  { id: 'danta-phone', kind: 'image', aspect: '9/19.5', label: 'Danta Med on a phone', alt: 'Danta Med phone screen', path: '/public/media/danta-med/app-phone.png' },
  { id: 'danta-laptop', kind: 'image', aspect: '16/10', label: 'Danta Med notes', alt: 'Danta Med notes on a laptop', path: '/public/media/danta-med/notes-laptop.png' },
  { id: 'danta-demo', kind: 'video', aspect: '16/9', label: 'Danta Med demo', alt: 'De-identified Danta Med demo', path: '/public/media/danta-med/demo.mp4' },
  { id: 'parichaya-laptop', kind: 'image', aspect: '16/10', label: 'Parichaya flow', alt: 'Parichaya AI verification flow', path: '/public/media/parichaya/flow-laptop.png' },
  { id: 'parichaya-phone', kind: 'image', aspect: '9/19.5', label: 'liveness check', alt: 'Parichaya liveness check on a phone', path: '/public/media/parichaya/liveness-phone.png' },
  { id: 'atlas-desk', kind: 'image', aspect: '16/10', label: 'Bhotekoshi flood desk', alt: 'The Bhotekoshi flood desk on Ancoda Atlas: a map of affected districts with photographs pinned along the river', path: '/public/media/previews/atlas.jpg', src: '/media/previews/atlas.jpg', caption: 'The live flood desk at atlas.ancodalabs.com/bhotekoshi-flood.' },
  { id: 'atlas-browser', kind: 'image', aspect: '16/9', label: 'Atlas map', alt: 'Ancoda Atlas map', path: '/public/media/atlas/map-browser.png' },
  { id: 'atlas-phone', kind: 'image', aspect: '9/19.5', label: 'Atlas alerts', alt: 'Ancoda Atlas alerts on a phone', path: '/public/media/atlas/alerts-phone.png' },
  { id: 'viopose-rig', kind: 'figure', aspect: '5/3', label: 'VioPose sync rig', alt: 'A violinist with pose-estimation results from several methods compared around the instrument', path: '/public/media/viopose/sync-rig.jpg', src: '/media/wall/viopose-figure.webp', caption: 'Figure from the VioPose work at UMD. My part was the tools that sync and calibrate the camera, audio and motion recordings behind it.' },
  { id: 'policy-cover', kind: 'figure', aspect: '3/4', label: 'PRI report cover', alt: 'PRI inception report cover', path: '/public/media/policy/pri-report-cover.png' },
  { id: 'talk-nrb', kind: 'image', aspect: '16/9', label: 'NRB workshop', alt: 'Suryodaya Bikram Shahi speaking, the photograph on the Nepal Rastra Bank talk post', path: '/public/media/previews/talk-nrb.jpg', src: '/media/previews/talk-nrb.jpg' },
  { id: 'talk-rooms', kind: 'image', aspect: '4/3', label: 'Three rooms', alt: 'The photograph on the post Three rooms. One realization.', path: '/public/media/previews/talk-rooms.jpg', src: '/media/previews/talk-rooms.jpg' },
  { id: 'coverage-techpana', kind: 'image', aspect: '16/9', label: 'TechPana profile', alt: 'The photograph published with the TechPana profile of Ancoda Labs', path: '/public/media/previews/techpana.jpg', src: '/media/previews/techpana.jpg' },
  { id: 'coverage-techpana-tokenizer', kind: 'image', aspect: '16/9', label: 'TechPana tokenizer article', alt: 'The image published with the TechPana article on the Ancoda Devanagari tokenizer', path: '/public/media/previews/techpana-tokenizer.jpg', src: '/media/previews/techpana-tokenizer.jpg' },
  { id: 'coverage-fortune', kind: 'image', aspect: '1/1', label: 'Fortune Nepal post', alt: 'The preview image on the Fortune Nepal post', path: '/public/media/previews/ig-fortune.jpg', src: '/media/previews/ig-fortune.jpg' },
  { id: 'coverage-conclave', kind: 'image', aspect: '1/1', label: 'Digital Nepal Conclave post', alt: 'The preview image on the Digital Nepal Conclave post', path: '/public/media/previews/ig-conclave.jpg', src: '/media/previews/ig-conclave.jpg' },
];

/** Pictures taken from the linked pages themselves. Nothing here is drawn or cropped from another photo. */
const pagePreviews: Record<string, { src: string; alt: string; kind: MediaKind; width: number; height: number }> = {
  vista: { src: '/media/previews/vista.jpg', alt: 'The VISTA pipeline figure from the project page', kind: 'figure', width: 1600, height: 777 },
  'devanagari-tokenizer': { src: '/media/tokenizer/ancoda-tokenizer-poster.jpg', alt: 'Frame from the Ancoda tokenizer demo video', kind: 'figure', width: 1920, height: 1080 },
  'danta-med': { src: '/media/danta-med/danta-launch-poster.jpg', alt: 'Frame from the DANTA-Med launch film', kind: 'figure', width: 1920, height: 1080 },
  'parichaya-ai': { src: '/media/parichaya/parichaya-launch-poster.jpg', alt: 'Frame from the Parichaya AI launch film', kind: 'figure', width: 1920, height: 1080 },
  'ancoda-atlas': { src: '/media/atlas/atlas-launch-poster.jpg', alt: 'Frame from the Ancoda Atlas launch film', kind: 'figure', width: 1920, height: 1080 },
  'trajectory-survey': { src: '/media/wall/trajectory-us101.jpg', alt: 'Vehicles on US-101, with a constant-velocity guess of where four of them go next', kind: 'figure', width: 960, height: 600 },
  'viopose-tools': { src: '/media/wall/viopose-figure.webp', alt: 'Pose-estimation results compared around a violinist', kind: 'figure', width: 1400, height: 834 },
  ancoda: { src: '/media/previews/ancoda.png', alt: 'The social preview published by Ancoda Labs', kind: 'image', width: 1200, height: 630 },
};

export function previewFor(slug: string) {
  return pagePreviews[slug];
}

export function shareImageFor(slug: string): { image?: string; imageAlt?: string; imageWidth?: number; imageHeight?: number } {
  const found = pagePreviews[slug];
  return found ? { image: found.src, imageAlt: found.alt, imageWidth: found.width, imageHeight: found.height } : {};
}

export function mediaById(id: string): MediaDef {
  const found = media.find((slot) => slot.id === id);
  if (!found) throw new Error(`Unknown media slot: ${id}`);
  return found;
}
