import type React from 'react';

export default function References() {
  return (
    <section className="section" id="references" aria-labelledby="references-h">
    <div className="wrap">
      <div className="grid grid--top">
        <div className="span-5 stack-4">
          <h2 id="references-h">Deepfake papers and datasets behind the model</h2>
          <p className="t-lead">The data it was trained and tested on, and the methods it is built from. The code, results and protocol are on GitHub.</p>
          <div className="btn-row"><a className="btn btn--secondary" href="https://github.com/NihaalNO/DeepShield-MF">Read the code on GitHub</a></div>
        </div>
        <div className="frame frame--split frame--lit span-6 start-7">
          <div className="stage stage--fade-b"><div className="at-corner to-edge" style={{'--ax': '56px', '--ay': '56px'} as React.CSSProperties}>
            <div className="ui ui-panel ds-refpanel">
              <div className="ds-refpanel__head"><span>References</span><span className="ds-list__count">8 sources</span></div>
              <ul className="ds-refs">
                <li><img className="ds-refs__icon" data-icon="si:arxiv" src="/assets/icons/arxiv.svg" alt="" width="24" height="24" loading="lazy" decoding="async" /><a href="https://arxiv.org/abs/1901.08971">FaceForensics++, Rössler et al.</a><span>2019</span></li>
                <li><img className="ds-refs__icon" data-icon="si:arxiv" src="/assets/icons/arxiv.svg" alt="" width="24" height="24" loading="lazy" decoding="async" /><a href="https://arxiv.org/abs/1909.12962">Celeb-DF, Li et al.</a><span>2020</span></li>
                <li><img className="ds-refs__icon" data-icon="si:google" src="/assets/icons/google.svg" alt="" width="24" height="24" loading="lazy" decoding="async" /><a href="https://research.google/blog/contributing-data-to-deepfake-detection-research/">DeepFakeDetection, Google and Jigsaw</a><span>2019</span></li>
                <li><img className="ds-refs__icon" data-icon="si:arxiv" src="/assets/icons/arxiv.svg" alt="" width="24" height="24" loading="lazy" decoding="async" /><a href="https://arxiv.org/abs/1512.03385">ResNet, He et al.</a><span>2016</span></li>
                <li><img className="ds-refs__icon" data-icon="si:arxiv" src="/assets/icons/arxiv.svg" alt="" width="24" height="24" loading="lazy" decoding="async" /><a href="https://arxiv.org/abs/2010.11929">Vision Transformer, Dosovitskiy et al.</a><span>2021</span></li>
                <li><img className="ds-refs__icon" data-icon="si:arxiv" src="/assets/icons/arxiv.svg" alt="" width="24" height="24" loading="lazy" decoding="async" /><a href="https://arxiv.org/abs/1610.02391">Grad-CAM, Selvaraju et al.</a><span>2017</span></li>
                <li><img className="ds-refs__icon" data-icon="si:opencv" src="/assets/icons/opencv.svg" alt="" width="24" height="24" loading="lazy" decoding="async" /><a href="https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet">YuNet face detector, OpenCV Zoo</a><span>2023</span></li>
                <li><img className="ds-refs__icon" data-icon="si:pytorch" src="/assets/icons/pytorch.svg" alt="" width="24" height="24" loading="lazy" decoding="async" /><a href="https://github.com/huggingface/pytorch-image-models">timm pretrained backbones</a><span>PyTorch</span></li>
              </ul>
            </div>
          </div></div>
        </div>
      </div>
    </div>
  </section>
  );
}
