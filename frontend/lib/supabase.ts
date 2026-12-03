'use client';
import { createClient, type SupabaseClient } from '@supabase/supabase-js';
import { config, configured } from './config';

let client: SupabaseClient | null = null;

/** The browser's Supabase client, or null when .env.local has no project settings. */
export function getSupabase(): SupabaseClient | null {
  if (!configured) return null;
  if (!client) {
    client = createClient(config.supabaseUrl, config.supabaseAnonKey, {
      auth: { persistSession: true, autoRefreshToken: true, detectSessionInUrl: true },
    });
  }
  return client;
}

/** Where Supabase sends people back to after the confirmation or reset email. */
export function pageUrl(path: string) {
  return new URL(path, window.location.origin).href;
}

/** True when a Supabase session is stored in this browser (no network, no client needed). */
export function hasStoredSession() {
  if (!configured) return false;
  try {
    const ref = new URL(config.supabaseUrl).hostname.split('.')[0];
    const raw = localStorage.getItem(`sb-${ref}-auth-token`);
    if (!raw) return false;
    const s = JSON.parse(raw);
    return Boolean(s && s.access_token && (!s.expires_at || s.expires_at * 1000 > Date.now() - 3600e3));
  } catch {
    return false;
  }
}
