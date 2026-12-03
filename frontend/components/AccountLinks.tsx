'use client';
import { useEffect, useState } from 'react';
import { hasStoredSession } from '@/lib/supabase';

function useSignedIn() {
  const [signedIn, setSignedIn] = useState(false);
  useEffect(() => setSignedIn(hasStoredSession()), []);
  return signedIn;
}

function Arrow() {
  return (
    <svg className="m-arrow" viewBox="0 0 12 12" aria-hidden="true">
      <path className="m-arrow__stem" d="M1 6h8" />
      <path className="m-arrow__head" d="M4.5 2.5 8 6l-3.5 3.5" />
    </svg>
  );
}

/** The page's main action: "Create an account", or "Open the dashboard" once this browser is signed in. */
export function MainAction({ arrow = false }: { arrow?: boolean }) {
  const signedIn = useSignedIn();
  return (
    <a className="btn btn--primary" href={signedIn ? '/dashboard/' : '/auth/#signup'}>
      {signedIn ? 'Open the dashboard' : 'Create an account'}
      {arrow && <Arrow />}
    </a>
  );
}

/** The nav's second word: "Sign in" for a visitor; once signed in the main button already opens the dashboard. */
export function SignInLink() {
  const signedIn = useSignedIn();
  if (signedIn) return null;
  return <a className="nav__link" href="/auth/">Sign in</a>;
}
