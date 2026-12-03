// Supabase client and settings shared by auth.html and app.html.
// Settings live in js/config.js. The anon key is the
// project's public key: Row Level Security in supabase/migrations decides what each user can read.
import { createClient } from 'https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.45.4/+esm';

let local = {};
try { local = (await import('./config.js')).config || {}; } catch { /* no config.js yet */ }

export const config = { backendUrl: 'http://127.0.0.1:5000', ...local };
export const configured = Boolean(config.supabaseUrl && config.supabaseAnonKey);
export const supabase = configured
  ? createClient(config.supabaseUrl, config.supabaseAnonKey, {
      auth: { persistSession: true, autoRefreshToken: true, detectSessionInUrl: true },
    })
  : null;

export async function currentSession() {
  if (!supabase) return null;
  const { data } = await supabase.auth.getSession();
  return data.session;
}

// Where Supabase sends people back to after the confirmation or reset email.
export function pageUrl(page) {
  return new URL(page, location.href).href.split('#')[0];
}
