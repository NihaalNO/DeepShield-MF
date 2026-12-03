import type { Metadata } from 'next';
import AppNav from '@/components/AppNav';
import AuthForm from '@/components/AuthForm';

export const metadata: Metadata = {
  title: 'Sign in: DeepShield-MF',
  description: 'Sign in or create a DeepShield-MF account to analyse face videos and keep a history of the results.',
  robots: { index: false },
};

export default function AuthPage() {
  return (
    <>
      <AppNav
        skipTo="#auth"
        links={[{ href: '/#dashboard', label: 'Dashboard' }, { href: '/#results', label: 'Results' }, { href: '/#references', label: 'References' }]}
        actions={<a className="btn btn--secondary" href="/">Back to the home page</a>}
      />
      <main id="auth"><div className="wrap"><AuthForm /></div></main>
    </>
  );
}
