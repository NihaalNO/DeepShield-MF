import type React from 'react';

export default function Method() {
  return (
    <section className="section ground-inverse" id="method" aria-labelledby="method-h" data-moment="line-carries-colour" data-moment-opts={'{"from": "base"}'}>
    <div className="wrap">
      <div className="grid grid--top">
        <div className="span-5 stack-4">
          <h2 id="method-h">2 of the original 4 parts were cut</h2>
          <p>The served model keeps ResNet50 and ViT and fine-tunes their top layers. Each change was measured on validation, 3 seeds a run.</p>
        </div>
        <div className="span-6 start-7 stack-4">
          <ul className="rows">
            <li><span className="rows__name">BiLSTM over 8 frames</span><span className="rows__value">Removed, −0.004</span><p>Shuffling the frames moved AUC by 0.0003: it learned no motion.</p></li>
            <li><span className="rows__name">FFT frequency branch</span><span className="rows__value">Removed, −0.005</span><p>Training took 11 times longer for a lower score.</p></li>
            <li><span className="rows__name">Whole frames as input</span><span className="rows__value">0.577 AUC</span><p>Face crops scored 0.750 with the same model.</p></li>
            <li><span className="rows__name">ViT-B/16 beside ResNet50</span><span className="rows__value">Kept, +0.066</span><p>The largest gain of any part.</p></li>
            <li><span className="rows__name">ResNet50 beside ViT-B/16</span><span className="rows__value">Kept, +0.016</span><p>Local texture the ViT misses, for 0.53 million parameters.</p></li>
            <li><span className="rows__name">Learned fusion gate</span><span className="rows__value">Tied, −0.003</span><p>Plain concatenation scored the same with fewer parameters.</p></li>
            <li className="ds-wide-only"><span className="rows__name">Per-frame augmentation</span><span className="rows__value">Kept, +0.022</span><p>0.796 AUC against 0.774 with no augmentation.</p></li>
          </ul>
          <a className="link" href="https://github.com/NihaalNO/DeepShield-MF#readme">Read the ablation on GitHub</a>
        </div>
      </div>
    </div>
  </section>
  );
}
