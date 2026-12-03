import type { Metadata } from 'next';
import AppNav from '@/components/AppNav';

export const metadata: Metadata = {
  title: 'Terms: DeepShield-MF',
  description: 'The terms for using the DeepShield-MF research dashboard and reading its verdicts.',
};

export default function TermsPage() {
  return (
    <>
      <AppNav skipTo="#legal" links={[]} actions={<a className="btn btn--secondary" href="/">Back to the home page</a>} />
      <main id="legal"><div className="wrap"><article className="legal">
  <h1>Terms</h1>
  <p className="muted">Short terms for a research tool.</p>
  <h2>A verdict is an estimate</h2>
  <p>DeepShield-MF gives a model's estimate, not proof. On DeepFakeDetection videos it never saw in training it misses 35% of fakes and flags 18% of real videos. Do not accuse anyone, publish a claim or take a decision on its verdict alone.</p>
  <h2>What you may upload</h2>
  <p>Upload only videos and photos you have the right to share, and never material that sexualises, harms or targets a person. The model judges faces; uploads without a face get no verdict.</p>
  <h2>No warranty</h2>
  <p>The service is provided as it is, without uptime or accuracy guarantees, and can change or stop at any time. The code is on GitHub under the repository's licence.</p>
</article></div></main>
    </>
  );
}
