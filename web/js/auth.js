// Sign in, sign up, password reset with Supabase Auth (email + password).
import { supabase, configured, pageUrl } from './supabase.js';

const TITLES = {
  signin: ['Sign in to DeepShield-MF', 'Your account keeps a history of every video and photo you analyse.'],
  signup: ['Create a DeepShield-MF account', 'An email and a password. We send one email to confirm the address.'],
  reset: ['Reset your password', 'We email you a link; it opens this page to set a new password.'],
  update: ['Choose a new password', 'You came here from the reset email. The new password works at once.'],
};
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const $ = (s, el = document) => el.querySelector(s);

if (!configured) {
  $('[data-not-configured]').hidden = false;
  document.querySelectorAll('form button[type="submit"]').forEach(b => { b.disabled = true; });
}

let recovering = false;

function show(mode) {
  if (!TITLES[mode]) mode = 'signin';
  if (mode === 'update' && !recovering) mode = 'reset';
  document.querySelectorAll('form[data-mode]').forEach(f => { f.hidden = f.dataset.mode !== mode; });
  document.querySelectorAll('[data-mode-link]').forEach(a => a.setAttribute('aria-current', String(a.dataset.modeLink === mode)));
  $('[data-switch]').hidden = mode === 'reset' || mode === 'update';
  const [title, lead] = TITLES[mode];
  $('[data-auth-title]').textContent = title;
  $('[data-auth-lead]').textContent = lead;
  document.title = `${title}: DeepShield-MF`;
}

function mode() { return (location.hash.match(/^#(signin|signup|reset|update)\b/) || [])[1] || 'signin'; }
addEventListener('hashchange', () => show(mode()));

// Back from a reset email: Supabase reads the link's tokens and fires PASSWORD_RECOVERY.
if (supabase) {
  supabase.auth.onAuthStateChange(event => {
    if (event === 'PASSWORD_RECOVERY') { recovering = true; history.replaceState(null, '', '#update'); show('update'); }
  });
  const { data } = await supabase.auth.getSession();
  if (data.session && !/type=recovery/.test(location.hash) && mode() !== 'update') {
    location.replace('app.html');
  }
}
show(/type=recovery/.test(location.hash) ? 'update' : mode());

// ---- one checker for every form: errors on submit only, under their fields ----
function fail(input, on) {
  const err = document.getElementById(input.getAttribute('aria-describedby'));
  input.setAttribute('aria-invalid', on ? 'true' : 'false');
  if (err) err.hidden = !on;
}
function check(form) {
  const bad = [];
  form.querySelectorAll('input').forEach(input => {
    const v = input.value;
    let ok = v.trim() !== '';
    if (ok && input.type === 'email') ok = EMAIL.test(v.trim());
    if (ok && input.minLength > 0) ok = v.length >= input.minLength;
    if (ok && input.name === 'password2') ok = v === form.elements.password.value;
    fail(input, !ok);
    if (!ok) bad.push(input);
  });
  return bad;
}
function say(form, text, kind = '') {
  const s = $('[data-status]', form);
  s.textContent = text;
  s.className = `ds-status ${kind ? `is-${kind}` : ''}`;
}
document.querySelectorAll('form[data-mode] input').forEach(input => {
  input.addEventListener('input', () => { if (input.getAttribute('aria-invalid') === 'true') fail(input, false); });
});

async function run(form, job) {
  const bad = check(form);
  if (bad.length) { say(form, bad.length === 1 ? '1 field to fix.' : `${bad.length} fields to fix.`, 'error'); bad[0].focus(); return; }
  const button = $('button[type="submit"]', form);
  button.disabled = true;
  const wait = setTimeout(() => say(form, 'Sending'), 300);
  try { await job(); }
  catch (e) { say(form, readable(e), 'error'); }
  finally { clearTimeout(wait); button.disabled = false; }
}

function readable(e) {
  const m = (e && e.message) || String(e);
  if (/invalid login credentials/i.test(m)) return 'The email or the password is wrong.';
  if (/email not confirmed/i.test(m)) return 'Confirm your email first: open the link we sent you.';
  if (/already registered|already exists/i.test(m)) return 'An account with this email exists. Sign in instead.';
  if (/rate limit|too many/i.test(m)) return 'Too many tries. Wait a minute and try again.';
  if (/failed to fetch|network/i.test(m)) return 'Supabase did not answer. Check your connection and try again.';
  return m;
}

const forms = Object.fromEntries([...document.querySelectorAll('form[data-mode]')].map(f => [f.dataset.mode, f]));

forms.signin.addEventListener('submit', e => { e.preventDefault(); run(forms.signin, async () => {
  const f = forms.signin.elements;
  const { error } = await supabase.auth.signInWithPassword({ email: f.email.value.trim(), password: f.password.value });
  if (error) throw error;
  say(forms.signin, 'Signed in. Opening the dashboard.', 'ok');
  location.assign('app.html');
}); });

forms.signup.addEventListener('submit', e => { e.preventDefault(); run(forms.signup, async () => {
  const f = forms.signup.elements;
  const { data, error } = await supabase.auth.signUp({
    email: f.email.value.trim(), password: f.password.value,
    options: { emailRedirectTo: pageUrl('app.html') },
  });
  if (error) throw error;
  // With "Confirm email" on (Supabase's default) there is no session until the link is opened.
  // An existing address comes back with no identities and no error: say the same thing, so the form
  // never tells a stranger which emails have accounts.
  if (data.session) { location.assign('app.html'); return; }
  forms.signup.reset();
  say(forms.signup, 'Your account request is in. Open the link in the email we sent to finish.', 'ok');
}); });

forms.reset.addEventListener('submit', e => { e.preventDefault(); run(forms.reset, async () => {
  const { error } = await supabase.auth.resetPasswordForEmail(forms.reset.elements.email.value.trim(), { redirectTo: pageUrl('auth.html') });
  if (error) throw error;
  say(forms.reset, 'If that email has an account, a reset link is on its way.', 'ok');
}); });

forms.update.addEventListener('submit', e => { e.preventDefault(); run(forms.update, async () => {
  const { error } = await supabase.auth.updateUser({ password: forms.update.elements.password.value });
  if (error) throw error;
  say(forms.update, 'Your new password is saved. Opening the dashboard.', 'ok');
  setTimeout(() => location.assign('app.html'), 900);
}); });
