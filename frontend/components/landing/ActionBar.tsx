import type React from 'react';
import { MainAction } from '@/components/AccountLinks';

export default function ActionBar() {
  return (
    <nav className="actionbar" aria-label="Quick actions">
  <MainAction />
</nav>
  );
}
