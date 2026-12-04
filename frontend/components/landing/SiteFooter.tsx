import type React from 'react';
import { MainAction } from '@/components/AccountLinks';

export default function SiteFooter() {
  return (
    <footer className="footer closing footer--dark ground-inverse" id="contact" aria-labelledby="close-h">
  <div className="wrap">
    <div className="closing__cta close--word">
      <div className="section-head--split">
        <div><h2 id="close-h">Check your first video today</h2><p className="t-lead">An email and a password are all it asks for.</p></div>
        <MainAction arrow />
      </div>
      <p className="close__word" aria-hidden="true">DeepShield-MF</p>
    </div>
    <div className="closing__links">
      <div className="grid">
        <div className="span-4 stack-4">
          <a className="nav__logo" href="#top"><span className="mark" data-mark="ring" aria-hidden="true"></span>DeepShield-MF</a>
          <p className="footer__lede">A research model that tells real face videos from manipulated ones.</p>
        </div>
        <div className="span-2 footer__col"><h3>Product</h3><ul><li><a href="#dashboard">Dashboard</a></li><li><a href="#how">Steps</a></li></ul></div>
        <div className="span-2 footer__col"><h3>Research</h3><ul><li><a href="#method">Method</a></li><li><a href="#results">Results</a></li><li><a href="#references">References</a></li><li><a href="/research/">Research results</a></li><li><a href="/about/">About the model</a></li></ul></div>
        <div className="span-2 footer__col"><h3>Account</h3><ul><li><a href="/auth/">Sign in</a></li><li><a href="/dashboard/">Your history</a></li></ul></div>
        <div className="span-2 footer__col"><h3>Project</h3><ul><li><a href="https://github.com/NihaalNO/DeepShield-MF">GitHub</a></li><li><a href="#faq">Questions</a></li><li><a href="/privacy/">Privacy</a></li><li><a href="/terms/">Terms</a></li></ul></div>
      </div>
      <div className="footer__legal">
        <span>&copy; 2026 DeepShield-MF</span>
        <div className="socials"></div>
        <span className="credits">Product names and logos are trademarks of their owners</span>
      </div>
    </div>
  </div>
</footer>
  );
}
