import type React from 'react';
import { MainAction } from '@/components/AccountLinks';

export default function Hero() {
  return (
    <section className="hero hero--collage" data-enter aria-labelledby="hero-h">
    <div className="wrap"><div className="hero-text grid hero__grid">
      <div className="hero__text span-5">
        <h1 id="hero-h">Deepfake detection for face videos</h1>
        <p className="hero__lead">Upload a clip: DeepShield-MF reads its faces with a fine-tuned ResNet50 and ViT, scores every segment and marks where it looked. 0.874 AUC on FaceForensics++.</p>
        <div className="btn-row"><MainAction arrow /><a className="btn btn--secondary" href="#results">See the test results</a></div>
        <p className="hero__proof">Trained on FaceForensics++ and Celeb-DF v2. Open source on GitHub.</p>
      </div>
      <div className="hero__art span-6 start-7" role="img" aria-label="The DeepShield-MF dashboard with a history of analysed videos, and a result card for an interview clip judged likely fake">
        <div className="ly-piece ly-piece--main d-win d-win--dark" aria-hidden="true">
          <div className="d-win__bar"><span className="d-win__dots"><i></i><i></i><i></i></span><span>DeepShield-MF · History</span></div>
          <div className="d-win__body">
            <div className="d-side">
              <span><i></i>Analyze</span><span className="is-on"><i></i>History</span><span><i></i>Results</span><span><i></i>References</span>
              <span className="d-side__label">Model</span><span><i></i>final_cdf</span><span><i></i>Threshold 0.816</span>
            </div>
            <div className="d-main">
              <div className="d-main__head"><h4>History</h4><span className="d-btn">New analysis</span></div>
              <div className="d-tabs"><span className="is-on">All 9</span><span>Fake 4</span><span>Real 5</span></div>
              <div className="d-rows d-rows--ds">
                <div className="d-row"><span className="d-thumb ds-heat ds-heat--a"></span><div><b>interview_take2.mp4</b><small>Video · 41 s · 6 segments</small></div><span className="num">0.88</span><span className="d-chip d-chip--out">Fake</span></div>
                <div className="d-row"><span className="d-thumb ds-heat ds-heat--b"></span><div><b>press_briefing.mov</b><small>Video · 2 min 10 s</small></div><span className="num">0.12</span><span className="d-chip">Real</span></div>
                <div className="d-row"><span className="d-thumb ds-heat ds-heat--c"></span><div><b>profile_photo.jpg</b><small>Photo · one face</small></div><span className="num">0.31</span><span className="d-chip">Real</span></div>
                <div className="d-row"><span className="d-thumb ds-heat ds-heat--a"></span><div><b>vlog_clip_03.mp4</b><small>Video · 18 s · 3 segments</small></div><span className="num">0.93</span><span className="d-chip d-chip--out">Fake</span></div>
                <div className="d-row"><span className="d-thumb ds-heat ds-heat--d"></span><div><b>panel_debate.mp4</b><small>Video · 5 min · 40 segments</small></div><span className="num">0.71</span><span className="d-chip d-chip--low">Check</span></div>
                <div className="d-row"><span className="d-thumb ds-heat ds-heat--b"></span><div><b>webcam_call.webm</b><small>Video · 26 s</small></div><span className="num">0.09</span><span className="d-chip">Real</span></div>
              </div>
            </div>
          </div>
        </div>
        <div className="ly-piece ly-piece--note d-card" aria-hidden="true" data-ly-steps="700">
          <div className="d-card__row"><h5>interview_take2.mp4</h5><span className="d-chip d-chip--out" data-step data-step-at="4">Likely fake</span></div>
          <div className="d-note__line" data-step><i>✓</i><span>Faces in <b>32 of 32</b> frames</span></div>
          <div className="d-note__line" data-step><i>✓</i><span><b>6 of 7</b> windows above 0.816</span></div>
          <div className="d-note__line" data-step><i className="warn">!</i><span>Calibrated P(fake) <b>0.88</b></span></div>
        </div>
      </div>
    </div></div>
  </section>
  );
}
