export interface NavItem {
  label: string;
  href: string;
}

export const nav: NavItem[] = [
  { label: 'Home', href: '/' },
  { label: 'Research', href: '/research' },
  { label: 'Ancoda Labs', href: '/ancoda' },
  { label: 'Publications', href: '/publications' },
  { label: 'Education', href: '/education' },
  { label: 'Experience', href: '/experience' },
  { label: 'Talks & policy', href: '/talks' },
  { label: 'About', href: '/about' },
];

export const cvHref = '/cv';

/** The publish prefix, with no trailing slash. Empty when the site is served from the domain root. */
export function siteBase(): string {
  return import.meta.env.BASE_URL.replace(/\/$/, '');
}

/** Drop the publish prefix and a trailing slash so route checks match the paths written in the source. */
export function stripBase(pathname: string): string {
  const base = siteBase();
  let path = pathname || '/';
  if (base && (path === base || path.startsWith(`${base}/`))) path = path.slice(base.length) || '/';
  if (path.length > 1 && path.endsWith('/')) path = path.slice(0, -1);
  return path || '/';
}

/** Prefix an in-site path when this build is published under a repository path. External and hash links stay put. */
export function withBase(href: string): string {
  if (!href.startsWith('/') || href.startsWith('//')) return href;
  const base = siteBase();
  if (!base || href === base || href.startsWith(`${base}/`)) return href;
  return href === '/' ? `${base}/` : `${base}${href}`;
}

export function isActive(href: string, pathname: string): boolean {
  const path = stripBase(pathname);
  const target = stripBase(href);
  return target === '/' ? path === '/' : path === target || path.startsWith(`${target}/`);
}
