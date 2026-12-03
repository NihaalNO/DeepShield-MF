import type React from 'react';

export default function Faq() {
  return (
    <section className="section g2m" id="faq" aria-labelledby="faq-h">
    <div className="wrap">
      <div className="grid grid--top">
        <div className="span-5 stack-4">
          <h2 id="faq-h">Questions</h2>
          <p className="muted">What the detector can and cannot tell you.</p>
          <a className="link" href="https://github.com/NihaalNO/DeepShield-MF/issues">Ask on GitHub</a>
        </div>
        <div className="faq span-6 start-7">
          <div className="faq__item"><h3>What does the detector judge in a video?</h3><p>Faces only. A video with no face in it gets no verdict.</p></div>
          <div className="faq__item"><h3>Where does my video go?</h3><p>To the analysis server as a temporary file, deleted after the request. History keeps names and scores, never videos.</p></div>
        </div>
      </div>
      <div className="grid">
        <div className="faq faq--more span-6 start-7">
          <div className="faq__item"><h3>Why do I need an account to check a video?</h3><p>Your history is kept per account. Sign-up takes an email and a password; Supabase stores both, and the analysis server never sees the password.</p></div>
          <div className="faq__item"><h3>How often is the video verdict wrong?</h3><p>On unseen DeepFakeDetection videos it flags 18% of real ones and misses 35% of fakes. Blurred or downscaled faces are judged worst.</p></div>
          <div className="faq__item"><h3>Is the deepfake probability exact?</h3><p>It is calibrated on validation data, where the calibration error fell from 0.092 to 0.044. Treat it as an estimate, not a measurement.</p></div>
          <div className="faq__item"><h3>Can I run the video check on my own machine?</h3><p>Yes. Clone the repository, start backend/app.py and run the frontend with npm run dev. A GPU is faster, and a CPU works too.</p></div>
        </div>
      </div>
    </div>
  </section>
  );
}
