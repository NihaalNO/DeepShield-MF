import type React from 'react';

/** The bar on the account pages: the logo back to the home page, a few words, and one action on the right. */
export default function AppNav({ links, skipTo, actions }: {
  links: { href: string; label: string }[];
  skipTo: string;
  actions: React.ReactNode;
}) {
  return (
    <header className="nav nav--centre">
      <div className="wrap nav__bar">
        <a className="skip-link" href={skipTo}>Skip to content</a>
        <a className="nav__logo" href="/"><span className="mark" data-mark="ring" aria-hidden="true" />DeepShield-MF</a>
        {links.length > 0 && (
          <nav className="nav__links" aria-label="Main">
            {links.map(l => <div className="nav__item" key={l.href}><a className="nav__link" href={l.href}>{l.label}</a></div>)}
          </nav>
        )}
        <div className="nav__actions dash-user">{actions}</div>
      </div>
    </header>
  );
}
