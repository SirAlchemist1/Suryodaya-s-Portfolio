export interface NavItem {
  label: string;
  href: string;
}

export const nav: NavItem[] = [
  { label: 'Home', href: '/' },
  { label: 'Research', href: '/research' },
  { label: 'Ancoda Labs', href: '/ancoda' },
  { label: 'Publications', href: '/publications' },
  { label: 'Talks & policy', href: '/talks' },
  { label: 'About', href: '/about' },
  { label: 'Playground', href: '/playground' },
];

export const cvHref = '/cv';

export function isActive(href: string, pathname: string): boolean {
  const path = pathname.replace(/\/$/, '') || '/';
  return href === '/' ? path === '/' : path === href || path.startsWith(`${href}/`);
}
