"""Export the research numbers the Streamlit "Research results" tab reads into one JSON file for the website.

    python scripts/export_web_research.py            # writes frontend/data/research.json

The website is a static export, so it cannot read results/ at runtime (results/ is not in Git). This copies
exactly what streamlit_app.py's load_research() reads, nothing else: the final evaluation of the four models on
the four test sets, the A-F ablation, and the robustness of C (frozen features) and the fine-tuned model.
"""
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "frontend" / "data" / "research.json"

DATASETS = [("ffpp_test", "FF++ c23 test"), ("celebdf_v1", "Celeb-DF v1"), ("celebdf_v2", "Celeb-DF v2"), ("dfd", "DFD (unseen)")]
MODELS = [("final_cdf", "Fine-tuned, FF++ + Celeb-DF (served)"), ("final", "Fine-tuned, FF++ only"),
          ("C", "C: ResNet50+ViT, frozen"), ("F", "F: full hybrid, frozen")]
METHODS = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]
ABLATION = {"A": "A · ResNet50", "B": "B · ViT", "C": "C · ResNet50+ViT", "D": "D · ResNet50+BiLSTM",
            "E": "E · ResNet50+ViT+BiLSTM", "F": "F · full hybrid (+FFT)"}
CONDITIONS = [("clean", "Clean"), ("jpeg_40", "JPEG q40"), ("blur_1", "Blur"), ("downscale_2", "Downscale ×2"),
              ("noise_10", "Noise"), ("brightness_0.6", "Dim ×0.6")]


def read_json(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def r4(x):
    return None if x is None else round(float(x), 4)


final = []
for ds, dlabel in DATASETS:
    for key, name in MODELS:
        files = [R / "final" / ds / f"{key}.json"] if key.startswith("final") else [R / "final" / ds / f"{key}_seed{s}.json" for s in range(3)]
        reps = [r for r in (read_json(f) for f in files) if r]
        if not reps:
            continue
        auc = [r["roc_auc"] for r in reps]
        row = {"dataset": ds, "datasetLabel": dlabel, "model": key, "modelLabel": name, "seeds": len(reps),
               "auc": r4(st.mean(auc)), "aucStd": r4(st.stdev(auc)) if len(auc) > 1 else 0,
               "balancedAcc": r4(st.mean(r["balanced_accuracy"] for r in reps)),
               "fakeRecall": r4(st.mean(r["fake_recall"] for r in reps)),
               "specificity": r4(st.mean(r["specificity"] for r in reps))}
        ci = reps[0].get("ci95_family_bootstrap", {}).get("roc_auc") if key.startswith("final") else None
        if ci:
            row["aucCi"] = [r4(ci[0]), r4(ci[1])]
        if ds == "ffpp_test" and all("per_method" in r for r in reps):
            row["perMethod"] = {m: r4(st.mean(r["per_method"][m]["roc_auc"] for r in reps)) for m in METHODS}
        final.append(row)

ablation = []
for r in csv.DictReader(open(R / "ffpp_c23" / "summary" / "ablation_table.csv", encoding="utf-8")):
    k = r["run"][0]
    if r["run"] == f"{k}_faces_T8" and k in ABLATION:
        ablation.append({"run": k, "label": ABLATION[k], "auc": r4(r["roc_auc_mean"]), "aucStd": r4(r["roc_auc_std"]),
                         "trainableParams": int(r["trainable_params"])})
ablation.sort(key=lambda a: a["run"])

acc = {}
for r in csv.DictReader(open(R / "ffpp_c23" / "summary" / "robustness.csv", encoding="utf-8")):
    if r["run"] == "C_faces_T8":
        key = "clean" if r["condition"] == "clean" else f"{r['condition']}_{r['level']}"
        acc.setdefault(key, []).append(float(r["roc_auc"]))
robust_final = read_json(R / "ffpp_c23" / "e2e_finetune_aug-frame_final" / "seed0" / "metrics" / "val_robustness.json") or {}
robustness = [{"condition": k, "label": lab, "frozenC": r4(st.mean(acc[k])) if k in acc else None,
               "fineTuned": r4(robust_final[k]["roc_auc"]) if k in robust_final else None} for k, lab in CONDITIONS]

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"source": "results/ (exported by scripts/export_web_research.py)", "datasets": [d for _, d in DATASETS],
                           "methods": METHODS, "final": final, "ablation": ablation, "robustness": robustness}, indent=1) + "\n",
               encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)}: {len(final)} final rows, {len(ablation)} ablation rows, {len(robustness)} conditions")
