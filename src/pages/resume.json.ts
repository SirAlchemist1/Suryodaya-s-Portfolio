/**
 * The CV as JSON, loosely following the JSON Resume schema (jsonresume.org).
 * Built from profile.ts, like everything else on the site.
 */
import type { APIRoute } from 'astro';
import { awards, education, experience, person, publications, skills } from '../content/profile';

const field = (item: object, key: string): string | undefined =>
  key in item && typeof (item as Record<string, unknown>)[key] === 'string' ? ((item as Record<string, unknown>)[key] as string) : undefined;

export const GET: APIRoute = () => {
  const founder = person.roles[0];
  const resume = {
    basics: {
      name: person.name,
      summary: person.oneLiner,
      email: person.links.email,
      phone: person.links.phone,
      location: { city: 'Kathmandu', countryCode: 'NP' },
      profiles: [
        { network: 'GitHub', url: person.links.github },
        { network: 'LinkedIn', url: person.links.linkedin },
        { network: 'ORCID', url: person.links.orcid },
        { network: 'Ancoda Labs', url: person.links.ancoda },
      ],
    },
    skills: skills.map((group) => ({ name: group.label, keywords: group.items })),
    work: [
      {
        name: founder.org,
        position: founder.title,
        startDate: founder.start,
        location: 'place' in founder ? founder.place : undefined,
        highlights: 'bullets' in founder && founder.bullets ? founder.bullets : [],
      },
      ...experience.map((job) => ({
        name: job.org,
        position: job.role,
        startDate: field(job, 'start'),
        endDate: field(job, 'end'),
        highlights: job.bullets,
      })),
    ],
    education: education.map((item) => ({
      institution: item.school,
      studyType: item.degree,
      startDate: field(item, 'start'),
      endDate: field(item, 'end'),
      score: field(item, 'gpa'),
    })),
    publications: publications.map((paper) => ({
      name: paper.title,
      publisher: paper.venue ?? undefined,
      status: paper.statusLabel,
      url: field(paper, 'arxivUrl'),
    })),
    awards: awards.map((award) => ({ title: award.title, awarder: award.org ?? undefined, date: award.year ?? undefined })),
    interests: person.interests.map((name) => ({ name })),
  };
  return new Response(JSON.stringify(resume, null, 2), { headers: { 'Content-Type': 'application/json; charset=utf-8' } });
};
