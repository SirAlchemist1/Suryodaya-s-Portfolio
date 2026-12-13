import { ancoda, education, experience, person } from '../content/profile';

export interface RecordEntry {
  when: string;
  title: string;
  org: string;
  /** GPA, supervisor line, or other secondary line under the institution. */
  subline?: string;
  detail?: string;
  notes: string[];
}

const field = (item: object, key: string): string | undefined =>
  key in item && typeof (item as Record<string, unknown>)[key] === 'string'
    ? ((item as Record<string, unknown>)[key] as string)
    : undefined;

export function datesOf(item: object): string {
  const start = field(item, 'start');
  const end = field(item, 'end');
  if (start && end) return `${start} – ${end}`;
  return start ?? end ?? '';
}

const isCurrent = (job: object) => field(job, 'end') === 'present';

/** Current roles first, then the rest in the order profile.ts lists them. */
export function experienceRecords(): RecordEntry[] {
  const founder = person.roles[0];
  const founderJob = {
    role: founder.title,
    org: 'place' in founder && founder.place ? `${founder.org}, ${founder.place}` : founder.org,
    start: ancoda.started,
    end: 'present',
    bullets: 'bullets' in founder && founder.bullets ? founder.bullets : [],
  };
  const jobs = [founderJob, ...experience.filter(isCurrent), ...experience.filter((job) => !isCurrent(job))];
  return jobs.map((job) => {
    const pi = field(job, 'pi');
    const summary = field(job, 'summary');
    const bullets = job.bullets.flatMap((bullet) => (typeof bullet === 'string' ? [bullet] : []));
    return {
      when: datesOf(job),
      title: job.role,
      org: pi ? `${job.org}, with ${pi}` : job.org,
      notes: summary ? [summary, ...bullets] : bullets,
    };
  });
}

export function educationRecords(): RecordEntry[] {
  return education.map((item) => ({
    when: datesOf(item),
    title: item.degree,
    org: item.school,
    subline: field(item, 'gpa'),
    detail: field(item, 'note'),
    notes: [],
  }));
}
