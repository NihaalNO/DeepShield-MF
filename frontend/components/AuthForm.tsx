'use client';
import { useEffect, useRef, useState } from 'react';
import Field from '@/components/Field';
import { configured } from '@/lib/config';
import { getSupabase, pageUrl } from '@/lib/supabase';

type Mode = 'signin' | 'signup' | 'reset' | 'update';
type Values = { email: string; password: string; password2: string };
type Status = { text: string; kind: '' | 'error' | 'ok' };

const TITLES: Record<Mode, [string, string]> = {
  signin: ['Sign in to DeepShield-MF', 'Your account keeps a history of every video and photo you analyse.'],
  signup: ['Create a DeepShield-MF account', 'An email and a password. We send one email to confirm the address.'],
  reset: ['Reset your password', 'We email you a link; it opens this page to set a new password.'],
  update: ['Choose a new password', 'You came here from the reset email. The new password works at once.'],
};
const ERRORS = {
  email: 'Write an email address with an @, like name@example.com.',
  password: 'Write a password of at least 8 characters.',
  signinPassword: 'Write your password.',
  password2: 'Write the same password again.',
  resetEmail: 'Write the email address of your account.',
};
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const EMPTY: Values = { email: '', password: '', password2: '' };

function modeFromHash(): Mode {
  const m = window.location.hash.match(/^#(signin|signup|reset|update)\b/);
  if (/type=recovery/.test(window.location.hash)) return 'update';
  return (m?.[1] as Mode) || 'signin';
}

function readable(e: unknown) {
  const m = e instanceof Error ? e.message : String(e);
  if (/invalid login credentials/i.test(m)) return 'The email or the password is wrong.';
  if (/email not confirmed/i.test(m)) return 'Confirm your email first: open the link we sent you.';
  if (/already registered|already exists/i.test(m)) return 'An account with this email exists. Sign in instead.';
  if (/rate limit|too many/i.test(m)) return 'Too many tries. Wait a minute and try again.';
  if (/failed to fetch|network/i.test(m)) return 'Supabase did not answer. Check your connection and try again.';
  return m;
}

/** Which fields fail for a mode, checked on submit only. */
function check(mode: Mode, v: Values) {
  const bad: (keyof Values)[] = [];
  if (mode !== 'update' && !EMAIL.test(v.email.trim())) bad.push('email');
  if (mode === 'signin' && !v.password) bad.push('password');
  if ((mode === 'signup' || mode === 'update') && v.password.length < 8) bad.push('password');
  if (mode === 'signup' && (!v.password2 || v.password2 !== v.password)) bad.push('password2');
  return bad;
}

export default function AuthForm() {
  const [mode, setMode] = useState<Mode>('signin');
  const [recovering, setRecovering] = useState(false);
  const [values, setValues] = useState<Values>(EMPTY);
  const [invalid, setInvalid] = useState<Set<keyof Values>>(new Set());
  const [status, setStatus] = useState<Status>({ text: '', kind: '' });
  const [busy, setBusy] = useState(false);
  const formRef = useRef<HTMLFormElement>(null);

  // the mode follows the address (#signin, #signup, #reset); a reset email's link lands on #update
  useEffect(() => {
    const sync = () => { setMode(modeFromHash()); setInvalid(new Set()); setStatus({ text: '', kind: '' }); };
    sync();
    window.addEventListener('hashchange', sync);
    const sb = getSupabase();
    if (!sb) return () => window.removeEventListener('hashchange', sync);
    const { data: sub } = sb.auth.onAuthStateChange(event => {
      if (event === 'PASSWORD_RECOVERY') {
        setRecovering(true);
        history.replaceState(null, '', '#update');
        setMode('update');
      }
    });
    sb.auth.getSession().then(({ data }) => {
      if (data.session && modeFromHash() !== 'update') window.location.replace('/dashboard/');
    });
    return () => { window.removeEventListener('hashchange', sync); sub.subscription.unsubscribe(); };
  }, []);

  const shown: Mode = mode === 'update' && !recovering && !/type=recovery/.test(globalThis.location?.hash ?? '') ? 'reset' : mode;
  const [title, lead] = TITLES[shown];
  useEffect(() => { document.title = `${title}: DeepShield-MF`; }, [title]);

  const set = (k: keyof Values) => (e: React.ChangeEvent<HTMLInputElement>) => {
    setValues(v => ({ ...v, [k]: e.target.value }));
    if (invalid.has(k)) setInvalid(s => { const n = new Set(s); n.delete(k); return n; });
  };

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const sb = getSupabase();
    if (!sb) return;
    const bad = check(shown, values);
    setInvalid(new Set(bad));
    if (bad.length) {
      setStatus({ text: bad.length === 1 ? '1 field to fix.' : `${bad.length} fields to fix.`, kind: 'error' });
      formRef.current?.querySelector<HTMLInputElement>(`[name="${bad[0]}"]`)?.focus();
      return;
    }
    setBusy(true);
    const wait = setTimeout(() => setStatus({ text: 'Sending', kind: '' }), 300);
    try {
      const email = values.email.trim();
      if (shown === 'signin') {
        const { error } = await sb.auth.signInWithPassword({ email, password: values.password });
        if (error) throw error;
        setStatus({ text: 'Signed in. Opening the dashboard.', kind: 'ok' });
        window.location.assign('/dashboard/');
      } else if (shown === 'signup') {
        const { data, error } = await sb.auth.signUp({ email, password: values.password, options: { emailRedirectTo: pageUrl('/dashboard/') } });
        if (error) throw error;
        // With "Confirm email" on (Supabase's default) there is no session until the link is opened. An
        // address that already has an account answers the same way, so the form never tells a stranger.
        if (data.session) { window.location.assign('/dashboard/'); return; }
        setValues(EMPTY);
        setStatus({ text: 'Your account request is in. Open the link in the email we sent to finish.', kind: 'ok' });
      } else if (shown === 'reset') {
        const { error } = await sb.auth.resetPasswordForEmail(email, { redirectTo: pageUrl('/auth/') });
        if (error) throw error;
        setStatus({ text: 'If that email has an account, a reset link is on its way.', kind: 'ok' });
      } else {
        const { error } = await sb.auth.updateUser({ password: values.password });
        if (error) throw error;
        setStatus({ text: 'Your new password is saved. Opening the dashboard.', kind: 'ok' });
        setTimeout(() => window.location.assign('/dashboard/'), 900);
      }
    } catch (err) {
      setStatus({ text: readable(err), kind: 'error' });
    } finally {
      clearTimeout(wait);
      setBusy(false);
    }
  }

  const button = { signin: 'Sign in', signup: 'Create an account', reset: 'Send a reset link', update: 'Save the new password' }[shown];

  return (
    <div className="auth">
      <div className="auth__aside">
        <h1>{title}</h1>
        <p className="t-lead muted">{lead}</p>
        <ul>
          <li>The video goes to the analysis server and is deleted after the request.</li>
          <li>Your history keeps the file name, the verdict and the scores.</li>
          <li>Accounts and emails are stored by Supabase; passwords are never sent to the analysis server.</li>
        </ul>
      </div>

      <div className="auth__card">
        {!configured && (
          <div className="auth__note">
            <p><b>Sign-in is not set up on this copy yet.</b></p>
            <p className="muted">Add your Supabase project URL and anon key to <code>frontend/.env.local</code> (see <code>.env.example</code>), then rebuild.</p>
          </div>
        )}

        {(shown === 'signin' || shown === 'signup') && (
          <nav className="auth__switch" aria-label="Account">
            <a href="#signin" aria-current={shown === 'signin'}>Sign in</a>
            <a href="#signup" aria-current={shown === 'signup'}>Create an account</a>
          </nav>
        )}

        <form ref={formRef} onSubmit={submit} noValidate key={shown}>
          {shown !== 'update' && (
            <Field id={`${shown}-email`} name="email" label="Email" type="email" autoComplete="email" inputMode="email" required
              value={values.email} onChange={set('email')} invalid={invalid.has('email')}
              error={shown === 'reset' ? ERRORS.resetEmail : ERRORS.email} />
          )}
          {shown !== 'reset' && (
            <Field id={`${shown}-pass`} name="password" type="password" required
              label={shown === 'signin' ? 'Password' : shown === 'update' ? 'New password, at least 8 characters' : 'Password, at least 8 characters'}
              autoComplete={shown === 'signin' ? 'current-password' : 'new-password'}
              value={values.password} onChange={set('password')} invalid={invalid.has('password')}
              error={shown === 'signin' ? ERRORS.signinPassword : ERRORS.password} />
          )}
          {shown === 'signup' && (
            <Field id="signup-pass2" name="password2" type="password" label="Password again" autoComplete="new-password" required
              value={values.password2} onChange={set('password2')} invalid={invalid.has('password2')} error={ERRORS.password2} />
          )}
          <div className="btn-row"><button className="btn btn--primary" type="submit" disabled={!configured || busy}>{button}</button></div>
          <p className={`ds-status ${status.kind ? `is-${status.kind}` : ''}`} role="status">{status.text}</p>
          {shown === 'signin' && <a className="ds-textbtn" href="#reset">Forgot your password?</a>}
          {shown === 'reset' && <a className="ds-textbtn" href="#signin">Back to sign in</a>}
          {shown === 'signup' && (
            <p className="t-small muted">
              We send one email to confirm the address. By creating an account you accept the <a href="/terms/">terms</a> and
              the <a href="/privacy/">privacy notice</a>.
            </p>
          )}
        </form>
      </div>
    </div>
  );
}
