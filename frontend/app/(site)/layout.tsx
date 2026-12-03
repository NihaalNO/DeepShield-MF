import type { Metadata, Viewport } from 'next';
import Script from 'next/script';

// The landing page, built on the taste-skill kit in public/assets (deal: hero collage, nav-centre, close-word,
// footer-dark, rhythm space, buttons arrow, mark ring, ground sage, palette candy-on-black, type suse;
// moment line-carries-colour in #method). The kit's scripts mount its motion, fragments and moment on the
// rendered page, so they load after React has hydrated it.
export const metadata: Metadata = {
  title: 'DeepShield-MF: deepfake detection for face videos',
  description:
    'Upload a video or photo and a fine-tuned ResNet50 and ViT model says whether the face in it was manipulated, with heatmaps and a segment timeline.',
  icons: { icon: { url: '/favicon.svg', type: 'image/svg+xml' } },
  openGraph: {
    type: 'website',
    title: 'DeepShield-MF: deepfake detection for face videos',
    description: 'A fine-tuned ResNet50 and ViT model that scores every segment of a face video and shows where it looked.',
    images: ['/share.jpg'],
  },
  twitter: { card: 'summary_large_image' },
  other: { 'site-kind': 'software', 'page-type': 'software' },
};

export const viewport: Viewport = { width: 'device-width', initialScale: 1, viewportFit: 'cover', themeColor: '#000000' };

const CSS = [
  '/assets/system.css',
  '/assets/ui/cards.css',
  '/assets/motion/motion.css',
  '/assets/backgrounds/backgrounds.css',
  '/assets/layout/layout.css',
  '/assets/icons/icon.css',
  '/css/theme.css',
  '/assets/layout/demo.css',
  '/assets/ui/base.css',
  '/assets/ui/files/fragment.css',
  '/assets/ui/stat/fragment.css',
  '/assets/ui/checklist/fragment.css',
  '/css/product.css',
  '/css/landing.css',
];

const BEFORE_PAINT = `document.documentElement.classList.add('m-enter');setTimeout(()=>document.documentElement.classList.add('m-enter-done'),700);
document.documentElement.classList.add('mo-js');setTimeout(()=>document.documentElement.classList.add('mo-safe'),2500);`;

export default function SiteLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-type="software" data-radius="soft" data-ground="sage" data-buttons="arrow" data-motion="" suppressHydrationWarning>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        {/* eslint-disable-next-line @next/next/no-page-custom-font */}
        <link href="https://fonts.googleapis.com/css2?family=SUSE:wght@400..700&family=JetBrains+Mono:wght@400..500&display=swap" rel="stylesheet" />
        {CSS.map(href => <link key={href} rel="stylesheet" href={href} />)}
        <script dangerouslySetInnerHTML={{ __html: BEFORE_PAINT }} />
        <script src="/assets/backgrounds/backgrounds.js" />
        <link rel="modulepreload" href="/assets/moments/moments.js" />
        <link rel="modulepreload" href="/assets/moments/lib.js" />
        <link rel="modulepreload" href="/assets/moments/line-carries-colour/moment.js" />
      </head>
      <body suppressHydrationWarning>
        {children}
        <Script type="module" src="/assets/system.js" strategy="lazyOnload" />
        <Script type="module" src="/assets/motion/motion.js" strategy="lazyOnload" />
        <Script type="module" src="/assets/layout/layout.js" strategy="lazyOnload" />
      </body>
    </html>
  );
}
