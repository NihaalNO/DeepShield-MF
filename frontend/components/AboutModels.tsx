'use client';
import { useEffect, useState } from 'react';
import { config } from '@/lib/config';
import type { Health } from '@/lib/types';

// The Streamlit console's About tab (streamlit_app.py): the model behind /predict and the one that can be switched
// in. Which one is live is read from the analysis server's /health; without an answer the fine-tuned model, the
// default (SERVE_MODEL=finetuned), is shown as served.
const FT = {
  key: 'finetuned',
  name: 'Fine-tuned ResNet50 + ViT',
  text: 'Trained on FF++ and Celeb-DF v2: 0.874 AUC on the FF++ test split and 0.956 on the Celeb-DF v2 test list (unseen videos of a dataset it trained on). Every ~10 s segment of a video is scored and shown; the verdict uses the middle segment, the reading it was evaluated on.',
  flow: ['YuNet face track', '32 frames', 'ResNet50 + ViT', '8-frame windows', 'Video score'],
};
const VIT = {
  key: 'vit',
  name: 'ViT frame classifier',
  text: 'Whole frames, no face crop. Trained on a random frame split, so its reported 88% frame accuracy is not a held-out estimate.',
  flow: ['Upload', '~2 frames/s', 'ViT-B/16 per frame', 'Majority vote'],
};

function Card({ m, live, served, switchTo }: { m: typeof FT; live: boolean | null; served: boolean; switchTo: string }) {
  return (
    <article className="model-card">
      <div className="model-card__head">
        <h2>{served ? 'Served' : 'Also available'}: {m.name}</h2>
        <span className={`badge-tag ${served && live ? 'is-live' : ''}`}>{served ? (live ? 'Live' : live === null ? 'Default' : 'Offline') : 'Off'}</span>
      </div>
      {served
        ? <p className="muted">Behind <code>/predict</code> on the Flask backend.</p>
        : <p className="muted">Switch with <code>SERVE_MODEL={switchTo}</code> in <code>.env</code> and restart the backend.</p>}
      <ol className="flow">{m.flow.map(s => <li key={s}><span>{s}</span></li>)}</ol>
      <p>{m.text}</p>
    </article>
  );
}

export default function AboutModels() {
  const [served, setServed] = useState<'finetuned' | 'vit'>('finetuned');
  const [live, setLive] = useState<boolean | null>(null);
  useEffect(() => {
    fetch(`${config.backendUrl}/health`, { cache: 'no-store' })
      .then(r => r.json() as Promise<Health>)
      .then(h => { setServed(h.serve_model); setLive(Boolean(h.model_loaded)); })
      .catch(() => setLive(null));
  }, []);
  const [a, b] = served === 'finetuned' ? [FT, VIT] : [VIT, FT];
  return (
    <div className="about-grid">
      <Card m={a} served live={live} switchTo={b.key} />
      <Card m={b} served={false} live={live} switchTo={b.key} />
    </div>
  );
}
