import type React from 'react';

export default function Steps() {
  return (
    <section className="section" id="how" aria-labelledby="how-h" style={{'--hm': '2'} as React.CSSProperties}>
    <div className="wrap">
      <div className="section-head"><h2 id="how-h">From upload to verdict in 3 steps</h2></div>
      <div className="grid">
        <article className="card card--row card--open span-4">
          <span className="step-num">1</span>
          <h3>Upload a video or a photo</h3>
          <p>MP4, MOV, AVI or WebM up to 100 MB, or a still with one face.</p>
          <div className="panel">
            <div className="stage stage--fade-b"><div className="at-rise fit" style={{'--fit-max': '340px', '--ax': 'max(24px, 50% - 170px)', '--ay': '40px'} as React.CSSProperties} data-ui-loop>
              <div className="ui ui-files" data-ui="files" data-reading={'Reading {n} of {total}'}>
                <div className="ui-files__status"><span className="ui-dot"></span><span data-files-status>4 files read</span></div>
                <ul className="ui-files__grid">
                  <li className="ui-file is-done"><span className="ui-file__icon"><img data-icon="video" src="/assets/icons/video.svg" alt="" width="40" height="40" loading="lazy" decoding="async" /></span><span className="ui-file__name">interview_take2</span><span className="ui-file__kind">MP4</span><span className="ui-file__bar"><i></i></span><span className="ui-file__check"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4.5 8.2 2.3 2.3 4.7-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg></span></li>
                  <li className="ui-file is-done"><span className="ui-file__icon"><img data-icon="video" src="/assets/icons/video.svg" alt="" width="40" height="40" loading="lazy" decoding="async" /></span><span className="ui-file__name">press_briefing</span><span className="ui-file__kind">MOV</span><span className="ui-file__bar"><i></i></span><span className="ui-file__check"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4.5 8.2 2.3 2.3 4.7-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg></span></li>
                  <li className="ui-file is-done"><span className="ui-file__icon"><img data-icon="image" src="/assets/icons/image.svg" alt="" width="40" height="40" loading="lazy" decoding="async" /></span><span className="ui-file__name">profile_photo</span><span className="ui-file__kind">JPG</span><span className="ui-file__bar"><i></i></span><span className="ui-file__check"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4.5 8.2 2.3 2.3 4.7-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg></span></li>
                  <li className="ui-file is-done"><span className="ui-file__icon"><img data-icon="video" src="/assets/icons/video.svg" alt="" width="40" height="40" loading="lazy" decoding="async" /></span><span className="ui-file__name">vlog_clip_03</span><span className="ui-file__kind">AVI</span><span className="ui-file__bar"><i></i></span><span className="ui-file__check"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4.5 8.2 2.3 2.3 4.7-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg></span></li>
                </ul>
              </div>
            </div></div>
          </div>
        </article>
        <article className="card card--row card--open span-4">
          <span className="step-num">2</span>
          <h3>Score 32 face frames per segment</h3>
          <p>YuNet crops the face in 32 frames; ResNet50 and ViT score 7 windows of 8.</p>
          <div className="panel">
            <div className="stage stage--fade-b"><div className="at-rise fit" style={{'--fit-max': '340px', '--ax': 'max(24px, 50% - 170px)', '--ay': '40px'} as React.CSSProperties}>
              <div className="ui ui-panel ui-checks" data-ui="checklist">
                <div className="ui-checks__head"><div className="ui-title">interview_take2.mp4</div><span className="ui-spacer"></span><div className="ui-meta" data-checks-count>3 of 5</div></div>
                <div className="ui-checks__bar"><i data-checks-bar style={{'--k': '0.6'} as React.CSSProperties}></i></div>
                <ul className="ui-checks__list">
                  <li className="ui-check is-done"><span className="ui-check__box"><svg viewBox="0 0 16 16"><path d="m4.5 8.2 2.3 2.3 4.7-5" /></svg></span><span className="ui-check__label">Face found in 32 of 32 frames</span></li>
                  <li className="ui-check is-done"><span className="ui-check__box"><svg viewBox="0 0 16 16"><path d="m4.5 8.2 2.3 2.3 4.7-5" /></svg></span><span className="ui-check__label">Cropped to 224 px, 1.3× margin</span></li>
                  <li className="ui-check is-done"><span className="ui-check__box"><svg viewBox="0 0 16 16"><path d="m4.5 8.2 2.3 2.3 4.7-5" /></svg></span><span className="ui-check__label">ResNet50 features read</span></li>
                  <li className="ui-check"><span className="ui-check__box"><svg viewBox="0 0 16 16"><path d="m4.5 8.2 2.3 2.3 4.7-5" /></svg></span><span className="ui-check__label">ViT-B/16 features read</span></li>
                  <li className="ui-check"><span className="ui-check__box"><svg viewBox="0 0 16 16"><path d="m4.5 8.2 2.3 2.3 4.7-5" /></svg></span><span className="ui-check__label">7 windows of 8 frames scored</span></li>
                </ul>
              </div>
            </div></div>
          </div>
        </article>
        <article className="card card--row card--open span-4">
          <span className="step-num">3</span>
          <h3>Read the video verdict and its timeline</h3>
          <p>Fake at 0.816 or above, with a calibrated probability for each segment.</p>
          <div className="panel">
            <div className="stage stage--fade-b"><div className="at-corner" style={{'--ax': '24px', '--ay': '40px'} as React.CSSProperties}>
              <div className="ui ui-panel ui-stat" data-ui="stat" data-from="0.79" data-to="0.88" data-values="74,91,88,86,79,62,81,84,90,93,87,85,89,88" data-prev="60,62,58,63,61,59,64,60,62,61,63,60,62,61">
                <div className="ui-stat__head">
                  <div className="ui-stat__top"><span className="ui-stat__label">Calibrated P(fake)</span><span className="ui-stat__range">Middle segment</span></div>
                  <div className="ui-stat__line"><span className="ui-stat__num" data-stat-num>0.88</span><span className="ui-stat__sub">threshold 0.816</span></div>
                </div>
                <div className="ui-stat__chart">
                  <svg className="ui-stat__svg" viewBox="0 0 400 120" preserveAspectRatio="none" aria-hidden="true"><path className="ui-stat__grid" d="M0 30.5H400M0 60.5H400M0 90.5H400" /><path className="ui-stat__cover" fillRule="evenodd" d="" /><g className="ui-stat__bars"></g></svg>
                  <div className="ui-stat__axis" aria-hidden="true"><span>0 s</span><span>20 s</span><span>41 s</span></div>
                </div>
              </div>
            </div></div>
          </div>
        </article>
      </div>
    </div>
  </section>
  );
}
