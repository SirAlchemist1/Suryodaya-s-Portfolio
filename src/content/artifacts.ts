/**
 * Artifacts: things a visitor can look at or play with, separate from the
 * written project pages. To add one, drop the file in public/media/, register it
 * in media.ts, and add an entry here. The Artifacts page and search pick it up.
 */

import { products } from './profile';

export type ArtifactKind = 'demo' | 'photo' | 'figure' | 'product';

export interface Artifact {
  id: string;
  title: string;
  kind: ArtifactKind;
  /** One or two plain sentences: what it is and why it is here. */
  caption: string;
  /** Media id from media.ts, for photos, figures and product pictures. */
  media?: string;
  /** Where the card leads: a demo page, a project page or a live site. */
  href: string;
  /** Short label for the link, e.g. "Open the demo". */
  action: string;
  tags: string[];
}

const atlas = products.find((item) => item.id === 'ancoda-atlas');
if (!atlas || !('floodUrl' in atlas) || !atlas.floodUrl) throw new Error('Atlas is missing its flood page');
const atlasFlood = atlas.floodUrl;

export const artifactKinds: { kind: ArtifactKind; label: string }[] = [
  { kind: 'demo', label: 'Demos' },
  { kind: 'photo', label: 'Photos' },
  { kind: 'figure', label: 'Figures' },
  { kind: 'product', label: 'Products' },
];

export const artifacts: Artifact[] = [
  {
    id: 'tokenizer-playground',
    title: 'Where a tokenizer cuts Nepali',
    kind: 'demo',
    caption:
      'Type any Nepali text and see it as bytes, code points and letter units (aksharas), and where a byte-level cut breaks a letter apart.',
    href: '/artifacts/tokenizer',
    action: 'Open the demo',
    tags: ['low-resource NLP', 'Devanagari'],
  },
  {
    id: 'journey-map',
    title: 'From Kathmandu and back',
    kind: 'demo',
    caption: 'Places lived and worked, with reach rings for Devanagari languages, Nepal products, and assistive VISTA research.',
    href: '/artifacts/journey',
    action: 'Open the map',
    tags: ['about'],
  },
  {
    id: 'aria-glasses',
    title: 'VISTA task categories',
    kind: 'photo',
    caption: 'Task categories from the VISTA project page, followed by TC07 modalities and annotations.',
    media: 'vista-teaser',
    href: '/research/vista',
    action: 'Read about VISTA',
    tags: ['egocentric AI', 'wearables', 'accessibility'],
  },
  {
    id: 'vista-sensors',
    title: 'What smart glasses record',
    kind: 'figure',
    caption: 'RGB video, SLAM cameras, eye tracking, audio, IMU and more: the streams VISTA asks models to use.',
    media: 'vista-aria',
    href: '/research/vista',
    action: 'Read about VISTA',
    tags: ['egocentric AI', 'multisensory', 'wearables'],
  },
  {
    id: 'vista-baseline',
    title: 'A multisensory baseline',
    kind: 'figure',
    caption: 'How the VISTA baseline fuses video with the other sensor streams before a vision-language model answers.',
    media: 'vista-overview',
    href: '/research/vista',
    action: 'Read about VISTA',
    tags: ['multisensory', 'vision-language models'],
  },
  {
    id: 'viopose',
    title: 'Violin, pose and sound',
    kind: 'figure',
    caption: 'From the VioPose work at UMD, where I built the tools that sync camera, audio and motion recordings.',
    media: 'viopose-rig',
    href: '/research/viopose-tools',
    action: 'Read about the tools',
    tags: ['multisensory', 'motion capture', 'music'],
  },
  {
    id: 'trajectory',
    title: 'Predicting where road users go',
    kind: 'figure',
    caption: 'US-101 trajectories from the NGSIM recordings: the path just driven, and a constant-velocity guess of the next two seconds. The subject of my first paper.',
    media: 'trajectory-cover',
    href: '/research/trajectory-survey',
    action: 'Read the survey page',
    tags: ['forecasting', 'autonomous driving'],
  },
  {
    id: 'danta-med',
    title: 'Danta Med',
    kind: 'product',
    caption: 'Silent launch teaser — consultation in Nepali, structured SOAP notes, on-device transcription.',
    media: 'danta-teaser',
    href: '/ancoda/danta-med',
    action: 'Open Danta Med',
    tags: ['healthcare', 'speech', 'on-device AI'],
  },
  {
    id: 'parichaya',
    title: 'Parichaya AI',
    kind: 'product',
    caption: 'Silent launch teaser — five Nepali ID types, four verification checks, in use by 2 payment service providers.',
    media: 'parichaya-teaser',
    href: '/ancoda/parichaya-ai',
    action: 'Read about Parichaya AI',
    tags: ['computer vision', 'identity verification'],
  },
  {
    id: 'atlas',
    title: 'Ancoda Atlas, live',
    kind: 'product',
    caption: 'The open-source disaster information platform that 17,000+ people used during the Bhotekoshi flood.',
    media: 'atlas-teaser',
    href: atlasFlood,
    action: 'Visit Atlas',
    tags: ['disaster response', 'open source'],
  },
];
