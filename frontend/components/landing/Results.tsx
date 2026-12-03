import type React from 'react';

export default function Results() {
  return (
    <section className="section" id="results" aria-labelledby="results-h">
    <div className="wrap">
      <div className="grid grid--top">
        <div className="span-5 stack-4">
          <h2 id="results-h">Tested once on 4 held-out video sets</h2>
          <p className="t-lead">Each test set was scored a single time, after the protocol was written down.</p>
          <ul className="ds-facts">
            <li>DeepFakeDetection, never seen in training: 0.814 AUC</li>
            <li>It catches 65% of those fakes and flags 18% of real videos</li>
            <li>The original hybrid scored 0.636 on the same videos</li>
          </ul>
          <a className="link" href="#references">See the datasets</a>
        </div>
        <div className="frame frame--split frame--lit span-6 start-7">
          <div className="stage stage--fade-b"><div className="at-corner to-edge" style={{'--ax': '56px', '--ay': '56px'} as React.CSSProperties}>
            <div className="ui ds-chart" role="img" aria-label="Test AUC of the served model against the original hybrid: FF++ 0.874 against 0.745, Celeb-DF v1 0.980 against 0.658, Celeb-DF v2 0.956 against 0.609, DeepFakeDetection 0.814 against 0.636">
              <p className="ds-chart__title">Video-level AUC on each test set</p>
              <div className="ds-chart__row"><span>FF++ c23 test</span><div className="ds-bars"><i style={{'--v': '74.5%'} as React.CSSProperties}></i><b style={{'--v': '87.4%'} as React.CSSProperties}></b></div><span className="num">0.874</span><small>95% CI 0.851 to 0.899 · original hybrid 0.745</small></div>
              <div className="ds-chart__row"><span>Celeb-DF v1</span><div className="ds-bars"><i style={{'--v': '65.8%'} as React.CSSProperties}></i><b style={{'--v': '98%'} as React.CSSProperties}></b></div><span className="num">0.980</span><small>95% CI 0.949 to 0.998 · original hybrid 0.658</small></div>
              <div className="ds-chart__row"><span>Celeb-DF v2</span><div className="ds-bars"><i style={{'--v': '60.9%'} as React.CSSProperties}></i><b style={{'--v': '95.6%'} as React.CSSProperties}></b></div><span className="num">0.956</span><small>95% CI 0.938 to 0.973 · original hybrid 0.609</small></div>
              <div className="ds-chart__row"><span>DeepFakeDetection</span><div className="ds-bars"><i style={{'--v': '63.6%'} as React.CSSProperties}></i><b style={{'--v': '81.4%'} as React.CSSProperties}></b></div><span className="num">0.814</span><small>95% CI 0.779 to 0.847 · original hybrid 0.636</small></div>
              <p className="ds-chart__key"><span className="ds-key ds-key--new"></span>Served model <span className="ds-key"></span>Original hybrid</p>
            </div>
          </div></div>
        </div>
      </div>
    </div>
  </section>
  );
}
