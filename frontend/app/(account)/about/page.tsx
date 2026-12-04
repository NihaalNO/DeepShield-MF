import type { Metadata } from 'next';
import AboutModels from '@/components/AboutModels';
import AppNav from '@/components/AppNav';

export const metadata: Metadata = {
  title: 'About the model: DeepShield-MF',
  description: 'What the DeepShield-MF deepfake detector is, how it reads a video, what it was trained and tested on, and its limits.',
};

// The facts below come from the project's own files: deepshield/serving.py and segments.py (the reading),
// docs/final_evaluation_protocol.md and results/final (training, threshold, calibration, test scores).
const SPEC: [string, string][] = [
  ['Backbones', 'ResNet50 and ViT-B/16 (ImageNet weights, from timm); ResNet50 layer4 and the last two ViT blocks are fine-tuned'],
  ['Fusion', 'The two feature vectors of each frame are concatenated and averaged over an 8-frame window; a small head scores the window'],
  ['Face crops', 'YuNet finds the face in every frame; crops are 224 × 224 with a 1.3× margin'],
  ['One segment', '32 face frames, read as 7 windows of 8 frames with 50% overlap; the segment score is the mean P(fake)'],
  ['A whole video', 'Cut into segments of about 8 to 11 s (at most 40); every segment is scored and the verdict reads the middle one'],
  ['Threshold', '0.816, chosen on validation (FF++ val + Celeb-DF v2 val) and frozen before any test'],
  ['Calibration', 'Platt scaling fitted on validation; calibration error 0.092 → 0.044'],
  ['Training data', 'FaceForensics++ c23, 360 training source families and 5 manipulation methods, plus Celeb-DF v2 videos outside its test lists'],
  ['Heatmaps', 'Grad-CAM on ResNet50 layer4 and the last ViT block, toward the verdict, one scale for all frames of the segment'],
];

export default function AboutPage() {
  return (
    <>
      <AppNav skipTo="#about" links={[{ href: '/dashboard/', label: 'Dashboard' }, { href: '/research/', label: 'Research' }, { href: '/about/', label: 'About' }]}
        actions={<a className="btn btn--secondary" href="/">Back to the home page</a>} />
      <main id="about">
        <div className="wrap">
          <section className="app-section" aria-labelledby="about-h">
            <div className="page-head">
              <h1 id="about-h">About the model</h1>
              <p className="t-lead muted">DeepShield-MF judges whether the face in a video or photo was manipulated. Two models can sit behind the analysis server; one is served at a time.</p>
            </div>
            <AboutModels />
          </section>

          <section className="app-section" aria-labelledby="desc-h">
            <h2 id="desc-h">How the served model reads a video</h2>
            <dl className="spec" style={{ marginTop: 'var(--s-5)' }}>
              {SPEC.map(([k, v]) => <div key={k} style={{ display: 'contents' }}><dt>{k}</dt><dd>{v}</dd></div>)}
            </dl>
          </section>

          <section className="app-section" aria-labelledby="found-h">
            <h2 id="found-h">What the research found <span className="muted h-sub">details in the README and on the research page</span></h2>
            <ul className="findings" style={{ marginTop: 'var(--s-5)' }}>
              <li>Fine-tuning the last backbone layers is the change that matters: 0.853 test AUC vs 0.752 with frozen features.</li>
              <li>The full hybrid (FFT branch + BiLSTM) is no better than mean-pooled ResNet50 + ViT; the BiLSTM ignores frame order.</li>
              <li>Face cropping is worth about +0.17 AUC over whole frames.</li>
              <li>Unseen manipulation methods cost 0.07–0.14 AUC; raw scores are miscalibrated until Platt-scaled.</li>
            </ul>
            <div className="ds-note ds-note--info" style={{ marginTop: 'var(--s-5)' }}>
              Analysis results are decision support, not proof of manipulation. See the <a href="/research/">research results</a> for every test score.
            </div>
          </section>
        </div>
      </main>
    </>
  );
}
