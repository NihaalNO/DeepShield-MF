import type { Metadata } from 'next';
import AppNav from '@/components/AppNav';

export const metadata: Metadata = {
  title: 'Privacy: DeepShield-MF',
  description: 'What DeepShield-MF stores about your account and your uploads, and for how long.',
};

export default function PrivacyPage() {
  return (
    <>
      <AppNav skipTo="#legal" links={[]} actions={<a className="btn btn--secondary" href="/">Back to the home page</a>} />
      <main id="legal"><div className="wrap"><article className="legal">
  <h1>Privacy</h1>
  <p className="muted">DeepShield-MF is a research project. This notice says what the web dashboard stores.</p>
  <h2>Your account</h2>
  <p>Sign-up and sign-in run on Supabase Auth. It stores your email address and a hash of your password; the project never sees the password itself. A copy of the email sits in a profile row only you can read.</p>
  <h2>Your uploads</h2>
  <p>A video or photo you analyse is sent to the analysis server, written to a temporary file for the length of the request and deleted when the answer is sent. Face frames for the heatmaps stay in the server's memory for the last 16 analyses only, and are gone when it restarts.</p>
  <h2>Your history</h2>
  <p>Each analysis adds one row to your history: the file name, the verdict, the scores, the number of segments and the time. Row Level Security lets only your account read or delete these rows. Delete a row from the dashboard and it is gone; delete the account and every row goes with it.</p>
  <h2>Nothing else</h2>
  <p>No analytics, advertising or tracking scripts run on these pages. The sign-in session is kept in your browser's local storage until you sign out.</p>
</article></div></main>
    </>
  );
}
