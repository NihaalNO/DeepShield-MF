import SiteNav from '@/components/landing/SiteNav';
import Hero from '@/components/landing/Hero';
import DashboardPreview from '@/components/landing/DashboardPreview';
import Steps from '@/components/landing/Steps';
import Method from '@/components/landing/Method';
import Results from '@/components/landing/Results';
import Faq from '@/components/landing/Faq';
import References from '@/components/landing/References';
import SiteFooter from '@/components/landing/SiteFooter';
import ActionBar from '@/components/landing/ActionBar';

// One section per screen (taste-skill layout): hero, the dashboard, the steps, the method (the moment),
// the results, questions, references, then the close and the footer.
export default function Home() {
  return (
    <>
      <SiteNav />
      <main id="top">
        <Hero />
        <DashboardPreview />
        <Steps />
        <Method />
        <Results />
        <Faq />
        <References />
      </main>
      <SiteFooter />
      <ActionBar />
    </>
  );
}
