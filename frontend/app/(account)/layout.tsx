import type { Viewport } from 'next';
import Script from 'next/script';

// Sign-in, the dashboard and the legal pages: the same kit tokens, palette and type as the landing page,
// laid out as ordinary app pages (css/product.css, .app-page).
export const viewport: Viewport = { width: 'device-width', initialScale: 1, viewportFit: 'cover', themeColor: '#000000' };

const CSS = ['/assets/system.css', '/assets/motion/motion.css', '/css/theme.css', '/css/product.css'];

export default function AccountLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="app-page" data-type="software" data-radius="soft" data-ground="sage" data-buttons="arrow" data-motion="" suppressHydrationWarning>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        {/* eslint-disable-next-line @next/next/no-page-custom-font */}
        <link href="https://fonts.googleapis.com/css2?family=SUSE:wght@400..700&family=JetBrains+Mono:wght@400..500&display=swap" rel="stylesheet" />
        {CSS.map(href => <link key={href} rel="stylesheet" href={href} />)}
        <link rel="icon" href="/favicon.svg" type="image/svg+xml" />
      </head>
      <body suppressHydrationWarning>
        {children}
        <Script type="module" src="/assets/motion/motion.js" strategy="lazyOnload" />
      </body>
    </html>
  );
}
