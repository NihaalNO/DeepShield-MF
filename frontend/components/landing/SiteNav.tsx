import type React from 'react';
import { MainAction, SignInLink } from '@/components/AccountLinks';

export default function SiteNav() {
  return (
    <header className="nav nav--centre">
  <div className="wrap nav__bar">
    <a className="skip-link" href="#top">Skip to content</a>
    <a className="nav__logo" href="#top"><span className="mark" data-mark="ring" aria-hidden="true"></span>DeepShield-MF</a>
    <nav className="nav__links" aria-label="Main">
      <div className="nav__item"><a className="nav__link" href="#dashboard">Dashboard</a></div>
      <div className="nav__item"><a className="nav__link" href="#method">Method</a></div>
      <div className="nav__item"><a className="nav__link" href="#results">Results</a></div>
      <div className="nav__item"><a className="nav__link" href="#references">References</a></div>
    </nav>
    <div className="nav__actions">
      <SignInLink />
      <MainAction />
    </div>
    <button className="nav__toggle" type="button" aria-expanded="false" aria-label="Menu">
      <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M2 5h14M2 13h14" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
    </button>
  </div>
</header>
  );
}
