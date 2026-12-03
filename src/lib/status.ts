export type Status =
  | 'published'
  | 'under-review'
  | 'preprint'
  | 'policy-report'
  | 'deployed'
  | 'in-use'
  | 'in-progress'
  | 'coming-soon'
  | 'exploration';

type Tone = 'deployed' | 'under-review' | 'in-progress' | 'coming-soon' | 'neutral';

export const statusMeta: Record<Status, { label: string; tone: Tone }> = {
  published: { label: 'Published', tone: 'deployed' },
  'under-review': { label: 'Under review', tone: 'under-review' },
  preprint: { label: 'Preprint', tone: 'neutral' },
  'policy-report': { label: 'Policy paper', tone: 'neutral' },
  deployed: { label: 'Deployed', tone: 'deployed' },
  'in-use': { label: 'In use', tone: 'deployed' },
  'in-progress': { label: 'In progress', tone: 'in-progress' },
  'coming-soon': { label: 'Coming soon', tone: 'coming-soon' },
  exploration: { label: 'Exploration in progress', tone: 'coming-soon' },
};

export const legendStatuses: Status[] = ['deployed', 'under-review', 'in-progress', 'coming-soon'];
