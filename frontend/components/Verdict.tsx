'use client';
// The analysis result, as the Streamlit console shows it (streamlit_app.py, Analyze tab): the verdict banner, the
// four figures, the segment timeline, the score gauge beside the window bar chart, the face crops, the per-frame
// heatmaps and the closing note. The ViT frame model gets its own view (fake-frame share and frame verdicts).
import type React from 'react';
import { useState } from 'react';
import { BarChart, COLOR, Gauge } from '@/components/charts';
import { config } from '@/lib/config';
import type { Heatmaps, Verdict, VitResult } from '@/lib/types';

const API = config.backendUrl;
const f2 = (x: number) => x.toFixed(2);
const f3 = (x: number) => x.toFixed(3);

// deletion test on validation (results/final/heatmap_deletion_val.json, docs/final_evaluation_protocol.md)
const HEATMAP_RELIABILITY = {
  real: 'On validation videos judged real, hiding each frame’s 5 hottest regions weakened the verdict more than hiding 5 random regions in 94% of videos, so these maps show what the model relied on.',
  fake: 'On validation videos judged fake, the maps passed the check only narrowly: the hottest regions mattered more than random ones in 65% of videos, but hiding them barely changed the fake evidence on average. Read them as a hint, not as the place where the manipulation is.',
};

function Kpi({ label, value, unit, foot, accent }: { label: string; value: string; unit?: string; foot: React.ReactNode; accent?: string }) {
  return (
    <div className="kpi">
      <p className="kpi__label">{accent && <i style={{ background: accent }} />}{label}</p>
      <p className="kpi__value">{value}{unit && <small>{unit}</small>}</p>
      <p className="kpi__foot">{foot}</p>
    </div>
  );
}

function Banner({ fake, eyebrow, detail, score, cap }: { fake: boolean; eyebrow: string; detail: string; score: string; cap: string }) {
  return (
    <div className={`verdict-banner ${fake ? 'is-fake' : 'is-real'}`}>
      <span className="verdict-banner__badge" aria-hidden="true">
        {fake
          ? <svg viewBox="0 0 24 24" width="28" height="28"><path d="M12 3 2 21h20L12 3Zm0 6v5m0 3v.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
          : <svg viewBox="0 0 24 24" width="28" height="28"><path d="m5 12.5 4.5 4.5L19 7.5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" /></svg>}
      </span>
      <div>
        <p className="verdict-banner__eyebrow">{eyebrow}</p>
        <p className="verdict-banner__headline">{fake ? 'Manipulation detected' : 'No manipulation detected'}</p>
        <p className="verdict-banner__detail">{detail}</p>
      </div>
      <div className="verdict-banner__score"><p className="verdict-banner__num">{score}</p><p className="verdict-banner__cap">{cap}</p></div>
    </div>
  );
}

export function FineTunedResult({ name, r, authHeaders }: { name: string; r: Verdict; authHeaders: () => Record<string, string> }) {
  const fake = r.label === 'fake';
  const score = r.score, thr = r.threshold;
  const side = score >= thr ? 'above' : 'below';
  const rule = r.rule ?? 'middle';
  let detail: string;
  if (r.mode === 'image') detail = `Score ${f2(score)} is ${side} the threshold ${f2(thr)} · single image, face repeated as one window`;
  else if (r.segments) {
    const ruleTxt = { middle: 'the middle segment', mean: 'the mean over segments', max: 'the highest segment' }[rule];
    const nFake = r.segments.filter(x => x.score != null && x.score >= thr).length;
    detail = `Score ${f2(score)} (${ruleTxt}) is ${side} the threshold ${f2(thr)} · ${nFake} of ${r.segments_scored} segments above it over ${Math.round(r.video_seconds ?? 0)} s`;
  } else detail = `Score ${f2(score)} is ${side} the threshold ${f2(thr)} · ${r.windows_fake} of ${r.window_probs.length} windows above it`;

  const faceFoot = r.mode === 'video' && r.segment_seconds
    ? `of ${r.frames_analyzed} frames, ${r.segment_seconds[0].toFixed(1)}–${r.segment_seconds[1].toFixed(1)} s of ${(r.video_seconds ?? 0).toFixed(1)} s`
    : 'one still image';
  const pc = r.p_calibrated;
  const flagged = (r.segments ?? []).filter((x, k) => k !== r.decider && x.score != null && x.score >= thr);

  return (
    <div className="result">
      <p className="result__title">Result <span className="muted">{name}</span></p>
      <Banner fake={fake} eyebrow="Verdict · fine-tuned ResNet50 + ViT" detail={detail} score={f2(score)} cap="video fake score" />

      <div className="kpis">
        <Kpi label="Video fake score" value={f3(score)} foot={`mean P(fake) over the windows · threshold ${f3(thr)}`} accent={fake ? COLOR.fake : COLOR.real} />
        {pc != null
          ? <Kpi label="Calibrated probability fake" value={`${Math.round(100 * pc)}`} unit="%" foot="if real and fake were equally likely; typically off by about 10 points" />
          : <Kpi label="Threshold" value={f3(thr)} foot="chosen on validation, then frozen" />}
        <Kpi label="Windows above threshold" value={`${r.windows_fake}`} unit={`/${r.window_probs.length}`} foot="8-frame windows, 50% overlap" />
        <Kpi label="Face found" value={`${Math.round(100 * (r.face_rate ?? 1))}`} unit="%" foot={faceFoot} />
      </div>

      {r.segments && r.segments.length > 1 && (
        <>
          <BarChart
            title="Whole video: score of every segment (32 frames, about 8-11 s each)"
            label={`Segment scores along the video against the threshold ${f2(thr)}`}
            threshold={thr} yLabel="Segment score" xLabel="Time in the video (s)"
            bars={r.segments.map((s, k) => ({
              key: String(k),
              x: `${Math.round((s.start_s + s.end_s) / 2)} s`,
              value: s.score,
              color: s.score != null && s.score >= thr ? COLOR.fake : COLOR.real,
              hover: `${s.start_s.toFixed(1)}-${s.end_s.toFixed(1)} s: ${s.score == null ? 'no face' : f2(s.score)}`,
              note: k === r.middle ? 'middle (evaluated)' : undefined,
            }))}
          />
          {flagged.length > 0 && !fake && (
            <div className="ds-note">
              {flagged.length} other segment{flagged.length > 1 ? 's' : ''} score{flagged.length > 1 ? '' : 's'} above the threshold
              ({flagged.slice(0, 4).map(x => `${Math.round(x.start_s)}–${Math.round(x.end_s)} s`).join(', ')}). The verdict uses the {rule} segment,
              the reading the model was evaluated on; check those passages yourself.
            </div>
          )}
        </>
      )}

      <div className="result__pair">
        <Gauge title={`Video fake score · threshold ${f2(thr)}`} value={score} threshold={thr} color={fake ? COLOR.fake : COLOR.real} format={f2} ticks={[0, 0.25, 0.5, 0.75, 1]} />
        {r.mode === 'video'
          ? <BarChart
              title="Window scores" label={`P(fake) of each 8-frame window against the threshold ${f2(thr)}`}
              threshold={thr} yLabel="P(fake)" xLabel="8-frame windows along the face track (50% overlap)"
              bars={r.window_probs.map((v, i) => ({ key: String(i), x: `W${i + 1}`, value: v, color: v >= thr ? COLOR.fake : COLOR.real, hover: `W${i + 1} (frames ${4 * i + 1}-${4 * i + 8}): P(fake) ${f3(v)}` }))} />
          : <div className="result__empty"><b>Single image</b><p>The model reads 8-frame windows; a still is one window of the same face, a case it was never tested on.</p></div>}
      </div>

      {r.thumbs && r.thumbs.length > 0 && (
        <div className="dash-card">
          <p className="dash-card__title">Face crops the model scored</p>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <div className={`thumbs ${r.thumbs.length === 1 ? 'thumbs--one' : ''}`}>{r.thumbs.map((src, i) => <img key={i} src={src} alt={`Face crop ${i + 1}`} />)}</div>
        </div>
      )}

      {r.explain_id && <Heatmaps id={r.explain_id} authHeaders={authHeaders} />}

      <div className="ds-note ds-note--info">
        The score is the model&rsquo;s mean P(fake) over 8-frame windows of the tracked face. It is not a calibrated probability. Trained on
        FaceForensics++ and Celeb-DF, it reached 0.874 AUC on the FF++ test split and 0.956 on the Celeb-DF v2 test list. On DeepFakeDetection,
        a dataset it never saw, it reached 0.814 AUC but caught only 65% of the fakes and called 18% of the real videos fake. Treat a verdict as
        a signal, not proof.{r.mode === 'image' && ' Stills were never part of its evaluation.'}
      </div>
    </div>
  );
}

function Heatmaps({ id, authHeaders }: { id: string; authHeaders: () => Record<string, string> }) {
  const [data, setData] = useState<Heatmaps | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [show, setShow] = useState<'heat' | 'orig'>('heat');

  async function load() {
    setBusy(true); setError('');
    try {
      const res = await fetch(`${API}/explain`, { method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeaders() }, body: JSON.stringify({ id }) });
      const j = await res.json();
      if (!res.ok) throw new Error(j.error || `The server answered ${res.status}`);
      setData(j as Heatmaps);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); }
  }

  return (
    <div className="stack-4">
      <p className="result__title">Why the model decided this <span className="muted">per-frame heatmaps of the scored segment</span></p>
      {!data && (
        <>
          <div><button className="btn btn--secondary" type="button" onClick={load} disabled={busy}>Show per-frame heatmaps</button></div>
          <p className="t-small muted" role="status">{busy ? 'Computing heatmaps for every frame' : ''}</p>
          {error && <div className="ds-note ds-note--error">{error}</div>}
        </>
      )}
      {data && (
        <>
          <div className="dash-card">
            <div className="dash-card__head">
              <p className="dash-card__title">Toward &ldquo;{data.verdict}&rdquo;: brighter = pushed the model toward this verdict</p>
              <div className="seg-switch" role="group" aria-label="Show">
                <button type="button" aria-pressed={show === 'heat'} onClick={() => setShow('heat')}>Heatmap</button>
                <button type="button" aria-pressed={show === 'orig'} onClick={() => setShow('orig')}>Original frames</button>
              </div>
            </div>
            <div className={`heat-grid ${data.frames.length === 1 ? 'heat-grid--one' : ''}`}>
              {data.frames.map((f, i) => (
                <figure key={i}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={show === 'heat' ? f.overlay : f.image} alt={`Frame ${i + 1}`} />
                  <figcaption>Frame {i + 1}</figcaption>
                </figure>
              ))}
            </div>
          </div>
          {data.frames.length > 1 && (
            <BarChart
              title="How much each frame drove the verdict" label="Mean heat of each frame of the scored segment"
              yLabel="Mean heat" xLabel="Frame of the scored segment" height={240}
              max={Math.max(...data.frames.map(f => f.heat_mean)) * 1.1 || 1} valueDigits={3}
              bars={data.frames.map((f, i) => ({ key: String(i), x: (i + 1) % 4 === 1 ? String(i + 1) : '', value: f.heat_mean, color: COLOR.served, hover: `Frame ${i + 1}: mean heat ${f3(f.heat_mean)}` }))}
            />
          )}
          <div className={`ds-note ${data.verdict === 'real' ? 'ds-note--info' : ''}`}>
            Grad-CAM of both branches (ResNet50 and ViT) toward the verdict, on one scale for all frames. {HEATMAP_RELIABILITY[data.verdict]}
          </div>
        </>
      )}
    </div>
  );
}

export function VitResultView({ name, r }: { name: string; r: VitResult }) {
  const fake = r.fake_percentage > r.real_percentage;
  const n = r.total_frames, unit = n === 1 ? 'frame' : 'frames';
  const timeline = r.timeline;
  const perFrame = timeline.map(([, f], i) => (i === 0 ? f : f - timeline[i - 1][1]) > 0);
  return (
    <div className="result">
      <p className="result__title">Result <span className="muted">{name}</span></p>
      <Banner fake={fake} eyebrow="Verdict" detail={`${r.fake_count} of ${n} sampled ${unit} classified as fake`} score={`${r.fake_percentage.toFixed(1)}%`} cap="fake-frame share" />
      <div className="kpis">
        <Kpi label="Frames analyzed" value={`${n}`} foot="sampled from the upload" />
        <Kpi label="Classified fake" value={`${r.fake_count}`} foot={`${r.fake_percentage.toFixed(1)}% of frames`} accent={COLOR.fake} />
        <Kpi label="Classified real" value={`${r.real_count}`} foot={`${r.real_percentage.toFixed(1)}% of frames`} accent={COLOR.real} />
        <Kpi label="Decision rule" value=">50" unit="%" foot="of frames fake for a fake verdict" />
      </div>
      <div className="result__pair">
        <Gauge title="Fake-frame share" value={r.fake_percentage} threshold={50} max={100} color={fake ? COLOR.fake : COLOR.real} format={v => `${v.toFixed(1)}%`} ticks={[0, 25, 50, 75, 100]} />
        {timeline.length > 1
          ? <BarChart
              title="Frame-by-frame verdicts" label="Each sampled frame's verdict, fake or real" yLabel="Verdict" xLabel="Sampled frame (about 2 per second)"
              height={240} showValues={false}
              bars={timeline.map(([t], i) => ({ key: String(t), x: String(t), value: 1, color: perFrame[i] ? COLOR.fake : COLOR.real, hover: `Frame ${t}: ${perFrame[i] ? 'fake' : 'real'}` }))} />
          : <div className="result__empty"><b>Single-frame input</b><p>A frame-by-frame timeline is shown for videos.</p></div>}
      </div>
      <div className="ds-note ds-note--info">
        The score is the share of sampled frames that the served ViT frame classifier labels fake. It is a vote count, not a calibrated
        probability, and the classifier was not evaluated on held-out videos. See <a href="/research/">Research results</a> for the evaluated video-level models.
      </div>
    </div>
  );
}
