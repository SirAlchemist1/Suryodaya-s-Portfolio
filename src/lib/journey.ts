import { education, experience, person, personal } from '../content/profile';

export interface JourneyStop {
  place: string;
  detail: string;
  note?: string;
}

const college = education[0];
const delhi = education[1];
const summer = education[2];
const harvard = experience.find((item) => item.org.startsWith('Harvard'));

const delhiYears = 'start' in delhi && delhi.start && 'end' in delhi && delhi.end ? `${delhi.start}–${delhi.end}` : '';

export const journey: JourneyStop[] = [
  {
    place: 'Kathmandu',
    detail: personal.school,
    note: personal.childhood,
  },
  {
    place: 'Delhi',
    detail: `${delhi.degree}, ${delhi.school}${delhiYears ? `, ${delhiYears}` : ''}`,
    note: 'note' in delhi ? delhi.note : undefined,
  },
  {
    place: 'College Park',
    detail: `${college.degree}, ${college.school}${('end' in college && college.end) ? `, ${college.end}` : ''}`,
    note: 'gpa' in college ? college.gpa : undefined,
  },
  {
    place: 'Boston',
    detail: harvard ? `${harvard.role}, ${harvard.org}` : summer.school,
    note: `${summer.degree}, ${summer.school}`,
  },
  {
    place: 'Kathmandu',
    detail: `${person.roles[0].title}, ${person.roles[0].org}`,
    note: `${person.roles[1].title}, ${person.roles[1].org}`,
  },
];
