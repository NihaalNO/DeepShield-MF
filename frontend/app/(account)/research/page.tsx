import type { Metadata } from 'next';
import AppNav from '@/components/AppNav';
import { COLOR, GroupedBars, HBars, LineChart, type Series } from '@/components/charts';
import research from '@/data/research.json';

// The Streamlit console's "Research results" tab (streamlit_app.py), from data/research.json, which
// scripts/export_web_research.py writes from results/ (the same files the console reads).
export const metadata: Metadata = {
  title: 'Research results: DeepShield-MF',
  description: 'How the DeepShield-MF models scored on held-out FaceForensics++, Celeb-DF and DeepFakeDetection videos, with the ablation and robustness tests.',
};

type Row = (typeof research.final)[number] & { aucCi?: number[]; perMethod?: Record<string, number> };
const final = research.final as Row[];
const DATASETS: [string, string][] = [['ffpp_test', 'FF++ c23 test'], ['celebdf_v1', 'Celeb-DF v1'], ['celebdf_v2', 'Celeb-DF v2'], ['dfd', 'DFD (unseen)']];
const MODELS: [string, string, string][] = [
  ['final_cdf', 'Fine-tuned, FF++ + Celeb-DF (served)', COLOR.served],
  ['final', 'Fine-tuned, FF++ only', COLOR.series2],
  ['C', 'C: ResNet50+ViT, frozen', COLOR.series3],
  ['F', 'F: full hybrid, frozen', COLOR.series4],
];
const get = (ds: string, model: string) => final.find(r => r.dataset === ds && r.model === model);
const f3 = (x: number) => x.toFixed(3);

function Tile({ ds, label }: { ds: string; label: string }) {
  const fin = get(ds, 'final_cdf'), base = get(ds, 'final');
  if (!fin) return <div className="kpi"><p className="kpi__label">{label}</p><p className="kpi__value">-</p><p className="kpi__foot">not evaluated</p></div>;
  const ci = fin.aucCi;
  return (
    <div className="kpi">
      <p className="kpi__label">{label} · AUC</p>
      <p className="kpi__value">{f3(fin.auc)}</p>
      <p className="kpi__foot">
        {ci && <>95% CI {f3(ci[0])}–{f3(ci[1])}</>}
        {base && <><br /><b className="delta">{(fin.auc - base.auc >= 0 ? '+' : '') + f3(fin.auc - base.auc)}</b> vs FF++-only model</>}
      </p>
    </div>
  );
}

export default function ResearchPage() {
  const ff = get('ffpp_test', 'final_cdf');

  const aucSeries: Series[] = MODELS.map(([key, name, color]) => {
    const rows = DATASETS.map(([ds]) => get(ds, key));
    return {
      name, color,
      values: rows.map(r => r?.auc ?? null),
      errLo: rows.map(r => (r ? (r.aucCi ? r.aucCi[0] : r.auc - r.aucStd) : null)),
      errHi: rows.map(r => (r ? (r.aucCi ? r.aucCi[1] : r.auc + r.aucStd) : null)),
    };
  });
  const rob = research.robustness;
  const ablation = [...research.ablation].reverse();
  const methods = research.methods;
  const methodSeries: Series[] = MODELS.slice(0, 3).map(([key, name, color]) => ({
    name, color, values: methods.map(m => get('ffpp_test', key)?.perMethod?.[m] ?? null),
  }));

  return (
    <>
      <AppNav skipTo="#research" links={[{ href: '/dashboard/', label: 'Dashboard' }, { href: '/research/', label: 'Research' }, { href: '/about/', label: 'About' }]}
        actions={<a className="btn btn--secondary" href="/">Back to the home page</a>} />
      <main id="research">
        <div className="wrap">
          <section className="app-section" aria-labelledby="research-h">
            <div className="page-head">
              <h1 id="research-h">Research results</h1>
              <div className="ds-note ds-note--info">
                Offline evaluation of the <b>research pipeline</b> (video level, face crops, held-out test sets, each scored once). The dashboard
                serves the model trained on <b>FF++ + Celeb-DF v2</b>; its Celeb-DF scores are same-dataset results (unseen videos, but celebrities
                it also saw in training).
              </div>
            </div>
          </section>

          <section className="app-section" aria-labelledby="served-h">
            <h2 id="served-h">Served model on held-out data <span className="muted h-sub">fine-tuned ResNet50 + ViT, trained on FF++ + Celeb-DF v2</span></h2>
            <div className="kpis" style={{ marginTop: 'var(--s-5)' }}>
              <Tile ds="ffpp_test" label="FF++ test" />
              <Tile ds="celebdf_v2" label="Celeb-DF v2" />
              <Tile ds="dfd" label="DFD, never seen" />
              <div className="kpi">
                <p className="kpi__label">FF++ test · balanced acc</p>
                <p className="kpi__value">{f3(ff?.balancedAcc ?? 0)}</p>
                <p className="kpi__foot">fake recall {f3(ff?.fakeRecall ?? 0)}<br />specificity {f3(ff?.specificity ?? 0)}</p>
              </div>
            </div>

            <div className="chart-grid">
              <GroupedBars title="Held-out and cross-dataset AUC" label="Video-level AUC of four models on four test sets"
                groups={DATASETS.map(([, l]) => l)} series={aucSeries} yMin={0.5} yMax={1} yLabel="Video-level AUC" />
              <LineChart title="Robustness to degradations (validation)" label="Validation AUC of the frozen-feature model C and the fine-tuned model under six conditions"
                categories={rob.map(r => r.label)} yMin={0.6} yMax={0.9} yLabel="Validation AUC"
                series={[
                  { name: 'C: frozen features', color: COLOR.series2, values: rob.map(r => r.frozenC) },
                  { name: 'Fine-tuned (final)', color: COLOR.served, values: rob.map(r => r.fineTuned) },
                ]} />
              <HBars title="Ablation: which branches help" label="Validation AUC of the six ablation rows A to F, three seeds each"
                rows={ablation.map(a => a.label)} xMin={0.6} xMax={0.8} xLabel="Validation AUC (3 seeds)"
                series={[{ name: 'Validation AUC', color: COLOR.series3, colors: ablation.map(a => (a.run === 'C' ? COLOR.served : COLOR.series3)), values: ablation.map(a => a.auc), errHi: ablation.map(a => a.aucStd) }]} />
              <HBars title="Per manipulation method (test split)" label="FF++ test AUC per manipulation method for three models"
                rows={methods} xMin={0.6} xMax={1} xLabel="FF++ test AUC (method vs all reals)" rowHeight={60} series={methodSeries} />
            </div>
            <p className="t-small muted" style={{ marginTop: 'var(--s-4)' }}>
              Error bars: the 95% family bootstrap interval for the fine-tuned models, one standard deviation over 3 seeds for C, F and the
              ablation rows. Row C, the simplest model that matches the full hybrid, is the one in colour.
            </p>
          </section>

          <section className="app-section" aria-labelledby="all-h">
            <h2 id="all-h">All final-evaluation numbers</h2>
            <div className="table-wrap" style={{ marginTop: 'var(--s-5)' }}>
              <table className="ds-table">
                <thead><tr><th>Dataset</th><th>Model</th><th className="num">Seeds</th><th className="num">AUC</th><th className="num">Balanced acc</th><th className="num">Fake recall</th><th className="num">Specificity</th></tr></thead>
                <tbody>
                  {DATASETS.flatMap(([ds, dl]) => MODELS.map(([key, name]) => {
                    const r = get(ds, key);
                    return r ? (
                      <tr key={ds + key}><td>{dl}</td><td>{name}</td><td className="num">{r.seeds}</td><td className="num">{f3(r.auc)}</td>
                        <td className="num">{f3(r.balancedAcc)}</td><td className="num">{f3(r.fakeRecall)}</td><td className="num">{f3(r.specificity)}</td></tr>
                    ) : null;
                  }))}
                </tbody>
              </table>
            </div>
            <div className="ds-note ds-note--info" style={{ marginTop: 'var(--s-5)' }}>
              Each model&rsquo;s threshold was chosen on its own validation data and frozen before testing. Thresholds transfer poorly between datasets
              (on DFD the served model catches 65% of fakes at its threshold), so AUC is the most comparable number across datasets.
            </div>
          </section>
        </div>
      </main>
    </>
  );
}
