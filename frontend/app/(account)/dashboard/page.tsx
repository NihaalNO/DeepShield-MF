import type { Metadata } from 'next';
import Dashboard from '@/components/Dashboard';

export const metadata: Metadata = {
  title: 'Dashboard: DeepShield-MF',
  description: 'Analyse a face video or photo with DeepShield-MF and keep the verdicts in your history.',
  robots: { index: false },
};

export default function DashboardPage() {
  return <Dashboard />;
}
