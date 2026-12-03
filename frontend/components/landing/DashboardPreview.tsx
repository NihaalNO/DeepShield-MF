import type React from 'react';

export default function DashboardPreview() {
  return (
    <section className="section" id="dashboard" aria-labelledby="dashboard-h">
    <div className="wrap">
      <div className="grid grid--top">
        <h2 id="dashboard-h" className="span-5">Every video you check, kept with its verdict</h2>
        <div className="span-6 start-7 stack-4">
          <p className="muted">The dashboard lists each analysis with its verdict and score. Open one to see its segment timeline and the face frames behind the verdict.</p>
          <a className="link" href="/dashboard/">Open the dashboard</a>
        </div>
      </div>
      <div className="ui app fill" role="img" aria-label="The dashboard: a list of analysed videos beside the open result for an interview clip, with its verdict, probability, segment timeline and face frames" data-ui-pause-host>
        <div className="app__pane app__pane--list">
          <div className="ds-list">
            <div className="ds-list__head"><span>History</span><span className="ds-list__count">12 analyses</span></div>
            <ul>
              <li className="is-open"><b>interview_take2.mp4</b><small>41 s · 6 segments</small><span className="ds-chip ds-chip--fake">Fake 0.88</span></li>
              <li><b>press_briefing.mov</b><small>2 min 10 s · 26 segments</small><span className="ds-chip">Real 0.12</span></li>
              <li><b>profile_photo.jpg</b><small>Photo · one face</small><span className="ds-chip">Real 0.31</span></li>
              <li><b>vlog_clip_03.mp4</b><small>18 s · 3 segments</small><span className="ds-chip ds-chip--fake">Fake 0.93</span></li>
              <li><b>panel_debate.mp4</b><small>5 min · 40 segments</small><span className="ds-chip ds-chip--warn">Check 0.71</span></li>
              <li><b>webcam_call.webm</b><small>26 s · 4 segments</small><span className="ds-chip">Real 0.09</span></li>
              <li><b>news_anchor.mp4</b><small>1 min 02 s · 12 segments</small><span className="ds-chip">Real 0.20</span></li>
              <li><b>speech_edit.mp4</b><small>33 s · 5 segments</small><span className="ds-chip ds-chip--fake">Fake 0.84</span></li>
              <li><b>selfie_video.mov</b><small>12 s · 2 segments</small><span className="ds-chip">Real 0.17</span></li>
              <li><b>podcast_cam.mp4</b><small>3 min · 36 segments</small><span className="ds-chip">Real 0.06</span></li>
            </ul>
          </div>
        </div>
        <div className="app__pane app__pane--open">
          <div className="ds-open">
            <div className="ds-open__head"><div><p className="ds-open__file">interview_take2.mp4</p><p className="ds-open__verdict">Likely fake</p></div><span className="ds-chip ds-chip--fake">Score 0.88 · threshold 0.816</span></div>
            <div className="ds-meter" aria-hidden="true"><i style={{'--v': '88%'} as React.CSSProperties}></i><b style={{'--t': '81.6%'} as React.CSSProperties}></b></div>
            <p className="ds-open__label">Segments, 0 to 41 s</p>
            <div className="ds-timeline" aria-hidden="true">
              <i style={{'--v': '74%'} as React.CSSProperties}></i><i style={{'--v': '91%'} as React.CSSProperties}></i><i className="is-mid" style={{'--v': '88%'} as React.CSSProperties}></i><i style={{'--v': '86%'} as React.CSSProperties}></i><i style={{'--v': '79%'} as React.CSSProperties}></i><i style={{'--v': '62%'} as React.CSSProperties}></i>
            </div>
            <p className="ds-open__label">Face frames of the middle segment</p>
            <div className="ds-frames" aria-hidden="true">
              <i className="ds-heat ds-heat--a"></i><i className="ds-heat ds-heat--b"></i><i className="ds-heat ds-heat--a"></i><i className="ds-heat ds-heat--c"></i>
              <i className="ds-heat ds-heat--d"></i><i className="ds-heat ds-heat--a"></i><i className="ds-heat ds-heat--b"></i><i className="ds-heat ds-heat--a"></i>
            </div>
            <p className="ds-open__label">Windows of 8 frames</p>
            <div className="ds-windows" aria-hidden="true"><span>0.91</span><span>0.88</span><span>0.93</span><span>0.85</span><span>0.90</span><span>0.86</span><span className="is-low">0.79</span></div>
          </div>
        </div>
      </div>
    </div>
  </section>
  );
}
