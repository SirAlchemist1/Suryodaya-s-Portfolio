import { existsSync } from 'node:fs';

export const cvPdf = '/cv/Suryodaya_Shahi_CV.pdf';
/** The CV link shows only once the PDF is in public/cv/. */
export const hasCv = existsSync(`public${cvPdf}`);
