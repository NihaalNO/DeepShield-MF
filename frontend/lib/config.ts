// Settings come from .env.local at build time (see .env.example). NEXT_PUBLIC_ values are public by design:
// the Supabase anon key is the project's public key, and Row Level Security decides what each user can read.
export const config = {
  supabaseUrl: process.env.NEXT_PUBLIC_SUPABASE_URL ?? '',
  supabaseAnonKey: process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ?? '',
  backendUrl: (process.env.NEXT_PUBLIC_BACKEND_URL || 'http://127.0.0.1:5000').replace(/\/+$/, ''),
};

export const configured = Boolean(config.supabaseUrl && config.supabaseAnonKey);
