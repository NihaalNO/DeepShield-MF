'use client';
import { useCallback, useEffect, useRef, useState } from 'react';
import type { Session } from '@supabase/supabase-js';
import AppNav from '@/components/AppNav';
import { config, configured } from '@/lib/config';
import { getSupabase } from '@/lib/supabase';
import { FineTunedResult, VitResultView } from '@/components/Verdict';
import type { AnalysisRow, Health, Verdict, VitResult } from '@/lib/types';

// The dashboard: the sign-in gate, upload to the analysis server (backend/app.py), the streamed result,
// Grad-CAM heatmaps, and the history kept in Supabase (public.analyses, one row per analysis).
const API = config.backendUrl;
const IMAGE = /\.(jpe?g|png|webp|bmp)$/i;
const fmt = (x: number | null | undefined, d = 3) => (x == null || Number.isNaN(x) ? '–' : Number(x).toFixed(d));
const secs = (s?: number | null) => (s == null ? '' : s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`);

/** A real verdict that rests on the middle segment can hide a fake part elsewhere: say where. */
function otherSegmentWarning(r: Verdict) {
  if (r.mode !== 'video' || !r.segments || r.label !== 'real') return '';
  const over = r.segments
    .map((s, k) => ({ s, k }))
    .filter(({ s, k }) => k !== r.decider && s && s.score != null && s.score >= r.threshold)
    .sort((a, b) => (b.s.score ?? 0) - (a.s.score ?? 0));
  if (!over.length) return '';
  const top = over[0].s;
  return `Another part of the video scored above the threshold: ${secs(top.start_s)} to ${secs(top.end_s)} (score ${fmt(top.score)}). The verdict reads the middle segment; check that part by eye.`;
}

export default function Dashboard() {
  const [session, setSession] = useState<Session | null>(null);
  const [health, setHealth] = useState<{ ok: boolean; text: string } | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [over, setOver] = useState(false);
  const [preview, setPreview] = useState<{ url: string; image: boolean } | null>(null);
  useEffect(() => {
    if (!file) { setPreview(null); return; }
    const url = URL.createObjectURL(file);
    setPreview({ url, image: IMAGE.test(file.name) || file.type.startsWith('image/') });
    return () => URL.revokeObjectURL(url);
  }, [file]);
  const [progress, setProgress] = useState<{ text: string; frac: number } | null>(null);
  const [result, setResult] = useState<{ name: string; r: Verdict | VitResult } | null>(null);
  const [error, setError] = useState('');
  const [history, setHistory] = useState<AnalysisRow[] | null>(null);
  const [historyError, setHistoryError] = useState('');
  const sessionRef = useRef<Session | null>(null);
  sessionRef.current = session;

  // ---------- sign-in gate ----------
  useEffect(() => {
    const sb = getSupabase();
    if (!sb) return;
    sb.auth.getSession().then(({ data }) => {
      if (!data.session) window.location.replace('/auth/#signin');
      else setSession(data.session);
    });
    const { data: sub } = sb.auth.onAuthStateChange((event, s) => {
      if (event === 'SIGNED_OUT' || !s) window.location.replace('/auth/#signin');
      else setSession(s);
    });
    return () => sub.subscription.unsubscribe();
  }, []);

  const authHeaders = (): Record<string, string> =>
    sessionRef.current ? { Authorization: `Bearer ${sessionRef.current.access_token}` } : {};

  // ---------- the analysis server ----------
  useEffect(() => {
    if (!session) return;
    fetch(`${API}/health`, { cache: 'no-store' })
      .then(r => r.json() as Promise<Health>)
      .then(h => setHealth(h.model_loaded
        ? { ok: true, text: `Analysis server ready: ${h.serve_model === 'finetuned' ? 'fine-tuned ResNet50 + ViT' : 'ViT frame model'} on ${h.device}, threshold ${fmt(h.threshold)}` }
        : { ok: false, text: `The analysis server answers but has no model loaded${h.model_error ? `: ${h.model_error}` : ''}` }))
      .catch(() => setHealth({ ok: false, text: `The analysis server at ${API} does not answer. Start it with: python backend/app.py` }));
  }, [session]);

  // ---------- history ----------
  const loadHistory = useCallback(async () => {
    const sb = getSupabase();
    if (!sb) return;
    const { data, error: e } = await sb.from('analyses').select('*').order('created_at', { ascending: false }).limit(100);
    if (e) { setHistoryError(`The history could not be read: ${e.message}. Has supabase/migrations/0001_accounts_and_history.sql been run?`); return; }
    setHistoryError('');
    setHistory(data as AnalysisRow[]);
  }, []);
  useEffect(() => { if (session) loadHistory(); }, [session, loadHistory]);

  async function saveHistory(name: string, r: Verdict | VitResult) {
    const sb = getSupabase();
    if (!sb) return;
    const row: Omit<AnalysisRow, 'id' | 'created_at'> = r.model_kind === 'vit'
      ? { file_name: name.slice(0, 255), media: r.mode, label: r.fake_percentage > r.real_percentage ? 'fake' : 'real',
          score: r.fake_percentage / 100, p_calibrated: null, threshold: 0.5, segments_scored: 1, segments_total: 1,
          video_seconds: null, other_segment_flag: false }
      : { file_name: name.slice(0, 255), media: r.mode === 'image' ? 'image' : 'video', label: r.label,
          score: r.score, p_calibrated: r.p_calibrated, threshold: r.threshold,
          segments_scored: r.segments_scored ?? 1, segments_total: r.segments ? r.segments.length : 1,
          video_seconds: r.video_seconds ?? null, other_segment_flag: Boolean(otherSegmentWarning(r)) };
    const { error: e } = await sb.from('analyses').insert(row);
    if (e) console.warn('History not saved:', e.message);
    loadHistory();
  }

  async function remove(row: AnalysisRow) {
    if (!window.confirm(`Delete "${row.file_name}" from your history? This cannot be undone.`)) return;
    const sb = getSupabase();
    const { error: e } = await sb!.from('analyses').delete().eq('id', row.id);
    if (e) window.alert(e.message); else loadHistory();
  }

  // ---------- analyse: POST /predict, read the server-sent events ----------
  async function analyse(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setError(''); setResult(null);
    setProgress({ text: 'Uploading', frac: 0.02 });
    const body = new FormData();
    body.append('file', file);
    let done: Verdict | null = null, failure = '', vit: VitResult | null = null;
    const isImage = IMAGE.test(file.name) || file.type.startsWith('image/');
    try {
      const res = await fetch(`${API}/predict`, { method: 'POST', body, headers: authHeaders() });
      if (!res.ok || !res.body) {
        const j = await res.json().catch(() => ({}) as Record<string, string>);
        throw new Error(j.error ? `${j.error}${j.detail ? `: ${j.detail}` : ''}` : `The server answered ${res.status}`);
      }
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let buf = '';
      for (;;) {
        const { value, done: end } = await reader.read();
        if (end) break;
        buf += value;
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          const line = buf.slice(0, i).split('\n').find(l => l.startsWith('data:'));
          buf = buf.slice(i + 2);
          if (!line) continue;
          const ev = JSON.parse(line.slice(5));
          if (ev.error) failure = ev.error;
          else if (ev.stage === 'plan') setProgress({ text: `Reading ${ev.segments} segment${ev.segments === 1 ? '' : 's'} of a ${secs(ev.video_seconds)} video`, frac: 0.05 });
          else if (ev.stage === 'segment') setProgress({ text: `Segment ${ev.done} of ${ev.of} scored`, frac: 0.05 + 0.9 * ev.done / ev.of });
          else if (ev.stage === 'done') done = ev as Verdict;
          else if ('fake_percentage' in ev) {
            // the ViT frame model: running counts after each sampled frame
            const timeline: [number, number][] = [...(vit?.timeline ?? []), [ev.total_frames, ev.fake_count]];
            vit = { model_kind: 'vit', mode: isImage ? 'image' : 'video', timeline, total_frames: ev.total_frames, fake_count: ev.fake_count,
                    real_count: ev.real_count, fake_percentage: ev.fake_percentage, real_percentage: ev.real_percentage };
            setProgress({ text: `${ev.total_frames} frames read`, frac: 0.5 });
          }
        }
      }
    } catch (err) {
      const m = err instanceof Error ? err.message : String(err);
      failure = /failed to fetch/i.test(m) ? `The analysis server at ${API} did not answer.` : m;
    }
    setProgress(null);
    if (failure) { setError(failure); return; }
    const final: Verdict | VitResult | null = done ?? vit;
    if (!final) { setError('The analysis ended without a result.'); return; }
    setResult({ name: file.name, r: final });
    await saveHistory(file.name, final);
  }

  async function signOut() {
    await getSupabase()?.auth.signOut();
    window.location.replace('/');
  }

  return (
    <>
      <AppNav
        skipTo="#analyze"
        links={[{ href: '#analyze', label: 'Analyze' }, { href: '#history', label: 'History' }, { href: '/research/', label: 'Research' }, { href: '/about/', label: 'About' }]}
        actions={<><b>{session?.user.email}</b><button className="btn btn--secondary" type="button" onClick={signOut}>Sign out</button></>}
      />
      <main>
        <div className="wrap">
          {!configured && (
            <div className="ds-note ds-note--error">
              <b>Sign-in is not set up.</b> Add your Supabase project URL and anon key to <code>frontend/.env.local</code>, then rebuild.
            </div>
          )}

          <section className="app-section" id="analyze" aria-labelledby="analyze-h">
            <div className="dash-grid">
              <div className="dash-box">
                <div className="stack-4">
                  <h1 id="analyze-h">Analyse a video or a photo</h1>
                  <p className="muted">The model judges faces. It reads 32 face frames per segment and scores 7 windows of 8.</p>
                  <p className={`health ${health ? (health.ok ? 'is-ok' : 'is-down') : ''}`}>{health?.text ?? 'Checking the analysis server'}</p>
                </div>
                <form onSubmit={analyse} noValidate>
                  <label className={`drop ${over ? 'is-over' : ''}`} onDragEnter={() => setOver(true)} onDragOver={() => setOver(true)} onDragLeave={() => setOver(false)} onDrop={() => setOver(false)}>
                    <input type="file" name="file" aria-describedby="file-hint" data-file
                      accept="video/*,image/*,.mp4,.mov,.avi,.mkv,.webm,.jpg,.jpeg,.png,.webp"
                      onChange={e => setFile(e.target.files?.[0] ?? null)} />
                    <span className="drop__name">{file ? file.name : 'Drop a file here or choose one'}</span>
                    <span className="t-small muted" id="file-hint">
                      {file ? `${(file.size / 1048576).toFixed(1)} MB · ${IMAGE.test(file.name) ? 'photo' : 'video'}` : 'MP4, MOV, AVI, MKV or WebM, or a JPG, PNG or WebP photo'}
                    </span>
                  </label>
                  <div className="btn-row" style={{ marginTop: 'var(--s-5)' }}>
                    <button className="btn btn--primary" type="submit" disabled={!health?.ok || !file || Boolean(progress)}>Analyse the file</button>
                  </div>
                </form>
                {progress && (
                  <div className="stack-4">
                    <p className="t-small" role="status">{progress.text}</p>
                    <div className="progress" aria-hidden="true"><i style={{ '--v': `${Math.round(progress.frac * 100)}%` } as React.CSSProperties} /></div>
                  </div>
                )}
              </div>

              <div className="dash-box preview">
                {preview
                  ? (preview.image
                    // eslint-disable-next-line @next/next/no-img-element
                    ? <img src={preview.url} alt={`Preview of ${file?.name}`} />
                    : <video src={preview.url} controls muted playsInline aria-label={`Preview of ${file?.name}`} />)
                  : <div className="result__empty"><b>No media selected</b><p>Drop a file on the left to preview it here.</p></div>}
              </div>
            </div>

            <div className="analysis" aria-live="polite">
              {error ? <div className="ds-note ds-note--error">{error}</div>
                : result ? (result.r.model_kind === 'vit'
                  ? <VitResultView name={result.name} r={result.r} />
                  : <FineTunedResult name={result.name} r={result.r} authHeaders={authHeaders} />)
                : <p className="muted">The verdict shows here: fake or real, the score against the threshold, the calibrated probability and, for a video, a timeline of every segment.</p>}
            </div>
          </section>

          <section className="app-section" id="history" aria-labelledby="history-h">
            <div className="stack-4">
              <h2 id="history-h">History</h2>
              <p className="muted">Every analysis on this account, newest first. The videos themselves are never kept.</p>
            </div>
            <div className="table-wrap" style={{ marginTop: 'var(--s-6)' }}>
              <table className="ds-table">
                <thead><tr><th>File</th><th>Verdict</th><th className="num">Score</th><th className="num">P(fake)</th><th className="num">Segments</th><th>When</th><th><span className="sr-only">Delete</span></th></tr></thead>
                <tbody>
                  {historyError ? <tr><td colSpan={7} className="muted-cell">{historyError}</td></tr>
                    : history === null ? <tr><td colSpan={7} className="muted-cell">Loading your history</td></tr>
                    : history.length === 0 ? <tr><td colSpan={7} className="muted-cell">No analyses yet. The first one you run appears here.</td></tr>
                    : history.map(a => (
                      <tr key={a.id}>
                        <td className="file" title={a.file_name}>{a.file_name}</td>
                        <td><span className={`ds-chip ${a.label === 'fake' ? 'ds-chip--fake' : a.other_segment_flag ? 'ds-chip--warn' : ''}`}>{a.label === 'fake' ? 'Fake' : a.other_segment_flag ? 'Real, check' : 'Real'}</span></td>
                        <td className="num">{fmt(a.score)}</td>
                        <td className="num">{a.p_calibrated == null ? '–' : `${Math.round(a.p_calibrated * 100)}%`}</td>
                        <td className="num">{a.media === 'image' ? 'photo' : `${a.segments_scored} of ${a.segments_total}`}</td>
                        <td className="muted-cell">{new Date(a.created_at).toLocaleString()}</td>
                        <td>
                          <button className="icon-btn" type="button" aria-label={`Delete ${a.file_name} from the history`} onClick={() => remove(a)}>
                            <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M5 4.5l.6 8.5h4.8l.6-8.5" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" /></svg>
                          </button>
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </section>

        </div>
      </main>
    </>
  );
}
