/**
 * MIT Media Lab application lens.
 * Narrative only. Every numeric fact, affiliation, status, and link
 * must resolve through src/content/profile.ts.
 */
import {
  ancoda,
  experience,
  person,
  products,
  publications,
} from '../profile';
import type { Status } from '../../lib/status';

function pub(id: string) {
  const p = publications.find((x) => x.id === id);
  if (!p) throw new Error(`profile missing publication: ${id}`);
  return p;
}

function product(id: string) {
  const p = products.find((x) => x.id === id);
  if (!p) throw new Error(`profile missing product: ${id}`);
  return p;
}

const vista = pub('vista');
const tokenizer = pub('devanagari-tokenizer');
const danta = product('danta-med');
const atlas = product('ancoda-atlas');
const tinyace = product('tinyace');
const harvard = experience.find((e) => e.org.includes('Harvard Ophthalmology'))!;
const umd = experience.find((e) => e.org.includes('Perception and Robotics'))!;

if (!('projectPage' in vista) || !vista.projectPage) {
  throw new Error('VISTA projectPage missing from profile');
}
if (!('arxivUrl' in tokenizer) || !tokenizer.arxivUrl || !tokenizer.code || !tokenizer.huggingface) {
  throw new Error('tokenizer links missing from profile');
}
if (!atlas.url || !atlas.repo) throw new Error('Atlas links missing from profile');
if (!tinyace.repo || !tinyace.collaborators?.length) {
  throw new Error('TinyACE facts missing from profile');
}
if (!umd.bullets.some((b) => b.includes('~30%'))) {
  throw new Error('UMD finger-joint fact missing from profile');
}
if (!harvard.bullets.some((b) => b.includes('997'))) {
  throw new Error('VISTA 997 fact missing from Harvard bullets in profile');
}

const dantaFacts = danta.facts ?? [];
const dantaDoctors = dantaFacts.find((f) => f.includes('20 doctors'));
const dantaSpeech = dantaFacts.find((f) => f.toLowerCase().includes('on-device'));
const dantaNotes = dantaFacts.find((f) => f.toLowerCase().includes('hospital server'));
const dantaIct = danta.recognition?.find((r) => r.includes('ICT Award'));
if (!dantaDoctors || !dantaSpeech || !dantaNotes || !dantaIct) {
  throw new Error('Danta Med facts missing from profile');
}
if (!atlas.facts.some((f) => f.includes('17k'))) {
  throw new Error('Atlas 17k fact missing from profile');
}
if (!atlas.features?.some((f) => f.includes('100+'))) {
  throw new Error('Atlas 100+ languages feature missing from profile');
}

export type LensLink = { label: string; href: string };

export type LensProject = {
  id: string;
  title: string;
  status: Status;
  statusLabel: string;
  body: string;
  links: LensLink[];
};

export const mediaLab = {
  meta: {
    title: 'For the Media Lab',
    description:
      'Curated path for MIT Media Lab reviewers: egocentric sensing, Devanagari systems, and deployed AI in Nepal.',
  },
  opening: {
    thesis:
      'I want to build wearable systems that sense more than their wearer can and help them act, by learning multisensory models of the world from egocentric data.',
    bio: [
      `I'm an AI researcher and founder from ${person.location.split(',')[0]}. I collected egocentric data at Harvard and aligned multisensory data at UMD, and now I ship AI in Nepal, where it has to work offline, on cheap hardware, in Nepali.`,
      'The six projects below are the work most relevant to the Media Lab.',
    ],
  },
  projects: [
    {
      id: 'vista',
      title: 'VISTA',
      status: vista.status,
      statusLabel: `${vista.statusLabel} · co-first author`,
      body: [
        'Blind and low-vision people ask practical questions as they move — will I trip over something? VISTA tests whether AI can answer those from what smart glasses see, hear, and sense.',
        `I co-led the dataset team at the ${harvard.org}. I recorded more than 1,000 sessions with Meta Project Aria glasses (997 made it into the benchmark), handled participant consent and face blurring, and automated parts of the annotation pipeline.`,
        'The benchmark pairs video with six sensor streams and evaluates 14 vision-language models. This is where my interest in multisensory, egocentric models comes from.',
      ].join(' '),
      links: [
        { label: `Paper (arXiv ${vista.arxiv})`, href: vista.arxivUrl },
        { label: 'Project page', href: vista.projectPage },
      ],
    },
    {
      id: 'viopose-tools',
      title: 'Multisensory sync tools',
      status: 'deployed',
      statusLabel: 'UMD Perception and Robotics Group',
      body: [
        'Recordings of violin playing only become usable once the camera, audio, and motion streams line up.',
        'I built the synchronization and calibration tools that align them, and a vector-correction module that cut finger-joint drift by about 30%.',
        'It taught me that most of the work in multisensory learning goes into getting the sensors to agree.',
      ].join(' '),
      links: [],
    },
    {
      id: 'devanagari-tokenizer',
      title: 'Devanagari tokenizer',
      status: tokenizer.status,
      statusLabel: 'Preprint · sole author',
      body: [
        'Standard tokenizers often split Devanagari inside a letter unit, which breaks how Nepali is written.',
        'I built a tokenizer that keeps those units intact, and I tested whether that matters at the model level — not only in token counts.',
        'The code and the tokenizers are public.',
      ].join(' '),
      links: [
        { label: `Paper (arXiv ${tokenizer.arxiv})`, href: tokenizer.arxivUrl },
        { label: 'Code', href: tokenizer.code },
        { label: 'Hugging Face', href: tokenizer.huggingface },
      ],
    },
    {
      id: 'danta-med',
      title: danta.name,
      status: danta.status,
      statusLabel: 'In use',
      body: [
        `${danta.name} is a clinical AI scribe for hospitals in Nepal.`,
        `${dantaSpeech}. Notes come from ${dantaNotes.charAt(0).toLowerCase()}${dantaNotes.slice(1)}.`,
        `${dantaDoctors.replace(/^Used by /i, '').replace(/\.$/, '')} use it.`,
        `It was built at ${ancoda.legalName.replace(' Pvt. Ltd.', '')}, which I founded, and it was a top-5 finalist (nominee) for Best Product at the ICT Award 2026 in Nepal.`,
      ].join(' '),
      links: [],
    },
    {
      id: 'ancoda-atlas',
      title: atlas.name,
      status: atlas.status,
      statusLabel: 'Deployed, open source',
      body: [
        'Atlas is a disaster-information platform for Nepal.',
        'It provides alerts, crowdsourced photos, a searchable name list, and AI news summaries in more than 100 languages.',
        'More than 17,000 people used it during the Bhotekoshi flood.',
      ].join(' '),
      links: [
        { label: 'Live site', href: atlas.url },
        { label: 'GitHub', href: atlas.repo },
      ],
    },
    {
      id: 'tinyace',
      title: tinyace.name,
      status: tinyace.status,
      statusLabel: 'In progress',
      body: [
        `${tinyace.name} is ongoing research with ${tinyace.collaborators.join(', ')}.`,
        'We are adapting small language models on edge devices to Nepali, starting with an offline farm assistant.',
      ].join(' '),
      links: [{ label: 'GitHub', href: tinyace.repo }],
    },
  ] satisfies LensProject[],
  groups: [
    {
      name: 'Multisensory Intelligence',
      lead: 'Prof. Paul Liang',
      why: 'VISTA showed me how much a wearable records beyond the camera: motion, eye gaze, audio, and position. I want to learn models that use all of it to understand what is happening around the wearer and what will happen next — and to test whether those models still work on the low-cost hardware people actually have in places like Nepal.',
    },
    {
      name: 'Camera Culture',
      lead: 'Prof. Ramesh Raskar',
      why: 'Helping a blind user perceive an obstacle is a form of making the invisible visible for health. I bring experience collecting real-world egocentric data with people, and experience putting AI into Nepali hospitals. I want to build perception that reaches people who are usually left out of the data.',
    },
    {
      name: 'Responsive Environments',
      lead: 'Prof. Joe Paradiso',
      why: 'My UMD work aligned camera, audio, and motion data from musicians, and I play guitar, keyboard and drums myself. I want to build sensing systems that people wear and that respond to them — by building physical prototypes, not only training models.',
    },
  ],
};
