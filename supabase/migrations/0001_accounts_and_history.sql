-- DeepShield-MF: accounts (emails) and analysis history.
-- Run once in the Supabase SQL editor (or `supabase db push`). Sign-up itself is Supabase Auth:
-- emails and password hashes live in auth.users; this file adds a readable profile per user and the
-- history the dashboard writes. Row Level Security keeps every row visible to its owner only.

-- one profile per account, copied from auth.users when someone signs up
create table if not exists public.profiles (
  id         uuid primary key references auth.users (id) on delete cascade,
  email      text not null,
  created_at timestamptz not null default now()
);

alter table public.profiles enable row level security;

drop policy if exists "Profiles: owner reads" on public.profiles;
create policy "Profiles: owner reads" on public.profiles
  for select to authenticated using ((select auth.uid()) = id);

create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
  insert into public.profiles (id, email) values (new.id, new.email)
  on conflict (id) do update set email = excluded.email;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute procedure public.handle_new_user();

-- keep the profile's email in step when a user changes it
drop trigger if exists on_auth_user_email_changed on auth.users;
create trigger on_auth_user_email_changed
  after update of email on auth.users
  for each row execute procedure public.handle_new_user();

-- accounts that existed before this migration
insert into public.profiles (id, email)
select id, email from auth.users where email is not null
on conflict (id) do nothing;

-- one row per analysis: the verdict and the scores, never the video
create table if not exists public.analyses (
  id                 bigint generated always as identity primary key,
  user_id            uuid not null default auth.uid() references auth.users (id) on delete cascade,
  file_name          text not null check (char_length(file_name) <= 255),
  media              text not null check (media in ('video', 'image')),
  label              text not null check (label in ('fake', 'real')),
  score              real not null check (score between 0 and 1),
  p_calibrated       real check (p_calibrated between 0 and 1),
  threshold          real not null,
  segments_scored    integer not null default 1,
  segments_total     integer not null default 1,
  video_seconds      real,
  other_segment_flag boolean not null default false,
  created_at         timestamptz not null default now()
);

create index if not exists analyses_user_created on public.analyses (user_id, created_at desc);

alter table public.analyses enable row level security;

drop policy if exists "Analyses: owner reads" on public.analyses;
create policy "Analyses: owner reads" on public.analyses
  for select to authenticated using ((select auth.uid()) = user_id);

drop policy if exists "Analyses: owner adds" on public.analyses;
create policy "Analyses: owner adds" on public.analyses
  for insert to authenticated with check ((select auth.uid()) = user_id);

drop policy if exists "Analyses: owner deletes" on public.analyses;
create policy "Analyses: owner deletes" on public.analyses
  for delete to authenticated using ((select auth.uid()) = user_id);
