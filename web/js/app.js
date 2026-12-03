// The dashboard: sign-in gate, upload to the analysis server (backend/app.py), the streamed result,
// Grad-CAM heatmaps, and the history kept in Supabase (table public.analyses, one row per analysis).
import { supabase, configured, config, currentSession } from './supabase.js';

const $ = (s, el = document) => el.querySelector(s);
const API = String(config.backendUrl || '').replace(/\/+$/, '');
const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? '–' : Number(x).toFixed(d));
const secs = s => (s == null ? '' : s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`);

// ---------- sign-in gate ----------
const gate = $('[data-gate]');
if (!configured) {
  gate.hidden = false;
  gate.innerHTML = '<b>Sign-in is not set up.</b> Add your Supabase project URL and anon key to <code>web/js/config.js</code>, then reload.';
  throw new Error('Supabase is not configured');
}
let session = await currentSession();
if (!session) { location.replace('auth.html#signin'); throw new Error('Signed out'); }
$('[data-user-email]').textContent = session.user.email;
supabase.auth.onAuthStateChange((event, s) => {
  if (event === 'SIGNED_OUT' || !s) location.replace('auth.html#signin');
  else session = s;
});
$('[data-sign-out]').addEventListener('click', async () => { await supabase.auth.signOut(); location.replace('index.html'); });
const authHeaders = () => ({ Authorization: `Bearer ${session.access_token}` });

// ---------- the analysis server ----------
const health = $('[data-health]');
let serverOk = false;
async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`, { cache: 'no-store' });
    const h = await r.json();
    serverOk = Boolean(h.model_loaded);
    health.className = `health ${serverOk ? 'is-ok' : 'is-down'}`;
    health.textContent = serverOk
      ? `Analysis server ready: ${h.serve_model === 'finetuned' ? 'fine-tuned ResNet50 + ViT' : 'ViT frame model'} on ${h.device}, threshold ${fmt(h.threshold)}`
      : `The analysis server answers but has no model loaded${h.model_error ? `: ${h.model_error}` : ''}`;
  } catch {
    serverOk = false;
    health.className = 'health is-down';
    health.textContent = `The analysis server at ${API} does not answer. Start it with: python backend/app.py`;
  }
  syncButton();
}

// ---------- the file ----------
const fileInput = $('[data-file]'), drop = $('[data-drop]'), analyzeBtn = $('[data-analyze]');
const IMAGE = /\.(jpe?g|png|webp|bmp)$/i;
function syncButton() { analyzeBtn.disabled = !(serverOk && fileInput.files.length); }
fileInput.addEventListener('change', () => {
  const f = fileInput.files[0];
  $('[data-file-name]').textContent = f ? f.name : 'Drop a file here or choose one';
  $('[data-file-hint]').textContent = f ? `${(f.size / 1048576).toFixed(1)} MB · ${IMAGE.test(f.name) ? 'photo' : 'video'}` : 'MP4, MOV, AVI, MKV or WebM, or a JPG, PNG or WebP photo';
  syncButton();
});
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, () => drop.classList.add('is-over')));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, () => drop.classList.remove('is-over')));

// ---------- analyse: POST /predict, read the server-sent events ----------
const pbox = $('[data-progress-box]'), ptext = $('[data-progress-text]'), pbar = $('[data-progress]');
const resultBox = $('[data-result]');
function progress(text, frac) { pbox.hidden = false; ptext.textContent = text; pbar.style.setProperty('--v', `${Math.round(frac * 100)}%`); }

$('[data-upload]').addEventListener('submit', async e => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  analyzeBtn.disabled = true;
  progress('Uploading', 0.02);
  const body = new FormData();
  body.append('file', file);
  let done = null, error = null;
  try {
    const res = await fetch(`${API}/predict`, { method: 'POST', body, headers: authHeaders() });
    if (!res.ok || !res.body) {
      const j = await res.json().catch(() => ({}));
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
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        const line = chunk.split('\n').find(l => l.startsWith('data:'));
        if (!line) continue;
        const ev = JSON.parse(line.slice(5));
        if (ev.error) { error = ev.error; continue; }
        if (ev.stage === 'plan') progress(`Reading ${ev.segments} segment${ev.segments === 1 ? '' : 's'} of a ${secs(ev.video_seconds)} video`, 0.05);
        else if (ev.stage === 'segment') progress(`Segment ${ev.done} of ${ev.of} scored`, 0.05 + 0.9 * ev.done / ev.of);
        else if (ev.stage === 'done') done = ev;
        else if ('fake_percentage' in ev) done = ev; // the ViT frame model's stream
      }
    }
  } catch (err) {
    error = /failed to fetch/i.test(String(err)) ? `The analysis server at ${API} did not answer.` : String(err.message || err);
  }
  pbox.hidden = true;
  syncButton();
  if (error || !done) { showError(error || 'The analysis ended without a result.'); return; }
  if (done.stage !== 'done') { showError('This server runs the ViT frame model; the dashboard needs SERVE_MODEL=finetuned.'); return; }
  renderResult(file.name, done);
  await saveHistory(file.name, done);
});

function showError(msg) {
  resultBox.replaceChildren();
  const p = document.createElement('div');
  p.className = 'ds-note ds-note--error';
  p.textContent = msg;
  resultBox.append(p);
}

// ---------- the result ----------
function otherSegmentWarning(r) {
  if (r.mode !== 'video' || !r.segments) return '';
  const over = r.segments.map((s, k) => ({ s, k })).filter(({ s, k }) => k !== r.decider && s && s.score != null && s.score >= r.threshold);
  if (r.label === 'real' && over.length) {
    const top = over.sort((a, b) => b.s.score - a.s.score)[0].s;
    return `Another part of the video scored above the threshold: ${secs(top.start_s)} to ${secs(top.end_s)} (score ${fmt(top.score)}). The verdict reads the middle segment; check that part by eye.`;
  }
  return '';
}

function renderResult(name, r) {
  resultBox.replaceChildren($('[data-result-tpl]').content.cloneNode(true));
  const fake = r.label === 'fake';
  resultBox.querySelector('.verdict').classList.add(fake ? 'verdict--fake' : 'verdict--real');
  $('[data-r-file]', resultBox).textContent = name;
  $('[data-r-label]', resultBox).textContent = fake ? 'Likely fake' : 'Likely real';
  $('[data-r-line]', resultBox).textContent = r.mode === 'image'
    ? 'A photo: one face, scored as one frame repeated.'
    : `${r.segments_scored} of ${r.segments.length} segments had a face; the verdict reads the segment at ${secs(r.segment_seconds[0])} to ${secs(r.segment_seconds[1])}.`;
  $('[data-r-score]', resultBox).textContent = fmt(r.score);
  $('[data-r-thr]', resultBox).textContent = fmt(r.threshold);
  $('[data-r-cal]', resultBox).textContent = r.p_calibrated == null ? '–' : `${Math.round(r.p_calibrated * 100)}%`;
  $('[data-r-win]', resultBox).textContent = `${r.windows_fake} of ${r.window_probs.length}`;
  const warn = otherSegmentWarning(r);
  if (warn) { const w = $('[data-r-warn]', resultBox); w.hidden = false; w.textContent = warn; }

  if (r.mode === 'video' && r.segments && r.segments.length > 1) {
    $('[data-r-timeline-box]', resultBox).hidden = false;
    const tl = $('[data-r-timeline]', resultBox);
    r.segments.forEach((s, k) => {
      const i = document.createElement('i');
      if (!s || s.score == null) { i.className = 'is-none'; i.title = `${secs(s && s.start_s)}: no face`; }
      else {
        i.style.setProperty('--v', `${Math.round(s.score * 100)}%`);
        i.className = s.score >= r.threshold ? 'is-fake' : '';
        i.title = `${secs(s.start_s)} to ${secs(s.end_s)}: ${fmt(s.score)}`;
      }
      if (k === r.decider) i.classList.add('is-decider');
      tl.append(i);
    });
    const thr = document.createElement('span');
    thr.className = 'seg-timeline__thr';
    thr.style.bottom = `${r.threshold * 100}%`;
    tl.append(thr);
    $('[data-r-dur]', resultBox).textContent = secs(r.video_seconds);
  }
  if (r.thumbs && r.thumbs.length) {
    $('[data-r-thumbs-box]', resultBox).hidden = false;
    const t = $('[data-r-thumbs]', resultBox);
    r.thumbs.forEach((src, j) => { const img = new Image(); img.src = src; img.alt = `Face frame ${j + 1}`; t.append(img); });
  }
  const btn = $('[data-r-explain]', resultBox), st = $('[data-r-explain-status]', resultBox);
  btn.addEventListener('click', async () => {
    btn.disabled = true;
    st.textContent = 'Computing the heatmaps, about 10 seconds';
    try {
      const res = await fetch(`${API}/explain`, { method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeaders() }, body: JSON.stringify({ id: r.explain_id }) });
      const j = await res.json();
      if (!res.ok) throw new Error(j.error || `The server answered ${res.status}`);
      const grid = $('[data-r-heat]', resultBox);
      j.frames.forEach((f, k) => {
        const fig = document.createElement('figure');
        const img = new Image(); img.src = f.overlay; img.alt = `Heatmap over face frame ${k + 1}`;
        const cap = document.createElement('figcaption'); cap.textContent = `Frame ${k + 1} · ${fmt(f.heat_mean, 2)}`;
        fig.append(img, cap); grid.append(fig);
      });
      st.textContent = `Warm areas pushed the model toward "${j.verdict}". Maps for "fake" verdicts are weaker evidence than for "real" ones.`;
      btn.hidden = true;
    } catch (err) {
      st.textContent = String(err.message || err);
      btn.disabled = false;
    }
  });
}

// ---------- history in Supabase ----------
const historyBody = $('[data-history]');
async function saveHistory(name, r) {
  const row = {
    file_name: name.slice(0, 255), media: r.mode === 'image' ? 'image' : 'video', label: r.label,
    score: r.score, p_calibrated: r.p_calibrated, threshold: r.threshold,
    segments_scored: r.segments_scored ?? 1, segments_total: r.segments ? r.segments.length : 1,
    video_seconds: r.video_seconds ?? null, other_segment_flag: Boolean(otherSegmentWarning(r)),
  };
  const { error } = await supabase.from('analyses').insert(row);
  if (error) console.warn('History not saved:', error.message);
  loadHistory();
}

async function loadHistory() {
  const { data, error } = await supabase.from('analyses').select('*').order('created_at', { ascending: false }).limit(100);
  historyBody.replaceChildren();
  const msg = text => { const tr = document.createElement('tr'); const td = document.createElement('td'); td.colSpan = 7; td.className = 'muted-cell'; td.textContent = text; tr.append(td); historyBody.append(tr); };
  if (error) { msg(`The history could not be read: ${error.message}. Has supabase/migrations/0001_accounts_and_history.sql been run?`); return; }
  if (!data.length) { msg('No analyses yet. The first one you run appears here.'); return; }
  for (const a of data) {
    const tr = document.createElement('tr');
    const cell = (text, cls) => { const td = document.createElement('td'); if (cls) td.className = cls; td.textContent = text; tr.append(td); return td; };
    const f = cell(a.file_name, 'file'); f.title = a.file_name;
    const v = document.createElement('td'); const chip = document.createElement('span');
    chip.className = `ds-chip ${a.label === 'fake' ? 'ds-chip--fake' : a.other_segment_flag ? 'ds-chip--warn' : ''}`;
    chip.textContent = a.label === 'fake' ? 'Fake' : a.other_segment_flag ? 'Real, check' : 'Real';
    v.append(chip); tr.append(v);
    cell(fmt(a.score), 'num');
    cell(a.p_calibrated == null ? '–' : `${Math.round(a.p_calibrated * 100)}%`, 'num');
    cell(a.media === 'image' ? 'photo' : `${a.segments_scored} of ${a.segments_total}`, 'num');
    cell(new Date(a.created_at).toLocaleString(), 'muted-cell');
    const d = document.createElement('td'); const del = document.createElement('button');
    del.className = 'icon-btn'; del.type = 'button'; del.setAttribute('aria-label', `Delete ${a.file_name} from the history`);
    del.innerHTML = '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M5 4.5l.6 8.5h4.8l.6-8.5" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    del.addEventListener('click', async () => {
      if (!confirm(`Delete "${a.file_name}" from your history? This cannot be undone.`)) return;
      const { error: e2 } = await supabase.from('analyses').delete().eq('id', a.id);
      if (e2) alert(e2.message); else loadHistory();
    });
    d.append(del); tr.append(d);
    historyBody.append(tr);
  }
}

checkHealth();
loadHistory();
