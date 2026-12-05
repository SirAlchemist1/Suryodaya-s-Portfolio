/**
 * Passport stamps: each part of the site, and each demo, gives one. The words are
 * Nepali; the meanings are their plain English glosses.
 */
export const stamps: { id: string; word: string; meaning: string; hint: string; path: string }[] = [
  { id: 'home', word: 'स्वागत', meaning: 'welcome', hint: 'Visit the home page', path: '/' },
  { id: 'work', word: 'अनुसन्धान', meaning: 'research', hint: 'Open Work', path: '/research' },
  { id: 'ancoda', word: 'आँकडा', meaning: 'data', hint: 'Visit Ancoda Labs', path: '/ancoda' },
  { id: 'artifacts', word: 'कलाकृति', meaning: 'artwork', hint: 'Open Artifacts', path: '/artifacts' },
  { id: 'papers', word: 'प्रकाशन', meaning: 'publication', hint: 'Open Publications', path: '/publications' },
  { id: 'about', word: 'परिचय', meaning: 'introduction', hint: 'Read About', path: '/about' },
  { id: 'stats', word: 'अङ्क', meaning: 'numbers', hint: 'See the numbers', path: '/stats' },
  { id: 'cv', word: 'विवरण', meaning: 'record', hint: 'Open the CV', path: '/cv' },
  { id: 'akshara', word: 'अक्षर', meaning: 'letter', hint: 'Type in the tokenizer demo', path: '' },
  { id: 'journey', word: 'यात्रा', meaning: 'journey', hint: 'Open a stop on the journey map', path: '' },
];
