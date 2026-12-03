// Landing page: when a Supabase session is stored in this browser, point the account links at the
// dashboard. It reads the stored session only (no network, no Supabase library on the landing page).
let cfg = {};
try { cfg = (await import('./config.js')).config || {}; } catch { /* not configured */ }

function signedIn() {
  try {
    const ref = new URL(cfg.supabaseUrl).hostname.split('.')[0];
    const raw = localStorage.getItem(`sb-${ref}-auth-token`);
    if (!raw) return false;
    const s = JSON.parse(raw);
    return Boolean(s && s.access_token && (!s.expires_at || s.expires_at * 1000 > Date.now() - 3600e3));
  } catch { return false; }
}

if (cfg.supabaseUrl && signedIn()) {
  document.querySelectorAll('[data-auth-signin]').forEach(a => { a.textContent = 'Your history'; a.href = 'app.html#history'; });
  document.querySelectorAll('[data-auth-main]').forEach(a => {
    a.href = 'app.html';
    const arrow = a.querySelector('svg');
    a.textContent = 'Open the dashboard';
    if (arrow) a.append(arrow);
  });
}
