/**
 * Journey map geometry and route copy. Reach numbers live in profile.journeyImpacts.
 */
import { journeyImpacts } from '../content/profile';

export { journeyImpacts };

export interface JourneyPlace {
  name: string;
  lon: number;
  lat: number;
}

export const journeyPlaces: Record<string, JourneyPlace> = {
  kathmandu: { name: 'Kathmandu', lon: 85.32, lat: 27.72 },
  delhi: { name: 'Delhi', lon: 77.21, lat: 28.61 },
  collegePark: { name: 'College Park', lon: -76.94, lat: 38.99 },
  boston: { name: 'Boston', lon: -71.06, lat: 42.36 },
};

export interface JourneyRouteStop {
  place: keyof typeof journeyPlaces;
  when: string;
  title: string;
  text: string;
}

/** Label placement on the map grid; Nepal stacks on the east margin to avoid overlap. */
export const journeyReachLabel: Record<
  (typeof journeyImpacts)[number]['id'],
  { x: number; y: number; anchor: 'start' | 'end' | 'middle' }
> = {
  devanagari: { x: 84, y: 36.5, anchor: 'end' },
  'nepal-hospitals': { x: 136, y: 10.5, anchor: 'end' },
  'nepal-fintech': { x: 136, y: 20.5, anchor: 'end' },
  'nepal-disaster': { x: 136, y: 30.5, anchor: 'end' },
  vista: { x: 21, y: 7, anchor: 'start' },
};

export const journeyRoute: JourneyRouteStop[] = [
  {
    place: 'kathmandu',
    when: 'to 2019',
    title: 'Kathmandu',
    text: 'Where I grew up. Head boy at Kendriya Vidyalaya, the Embassy of India school.',
  },
  {
    place: 'delhi',
    when: '2019 – 2023',
    title: 'Delhi',
    text: 'B.Tech in Software Engineering at Delhi Technological University on an ICCR scholarship; research on vehicle trajectory prediction and my first Springer paper.',
  },
  {
    place: 'collegePark',
    when: 'to Dec 2025',
    title: 'College Park',
    text: 'MS in Data Science at the University of Maryland, and multisensory sync tools for VioPose in the Perception and Robotics Group.',
  },
  {
    place: 'boston',
    when: '2025 – 2026',
    title: 'Boston',
    text: 'Harvard Ophthalmology AI & Robotics Lab: co-led egocentric data collection for VISTA, a benchmark for blind and low-vision assistance on smart glasses.',
  },
  {
    place: 'kathmandu',
    when: '2026 –',
    title: 'Kathmandu, again',
    text: 'Home. Founder and research lead at Ancoda Labs; visiting AI policy fellow at the Policy Research Institute; products built for Nepali hospitals, banks, and disaster response.',
  },
];