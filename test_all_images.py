"""Test all generated + real histopathology images through the API."""
import os
import requests

ARTIFACTS = r"C:\Users\SHORYA MISHRA\.gemini\antigravity\brain\57927ae3-3a22-496f-8687-e835ddd8db62"

tests = [
    ("AI-Generated Benign",          os.path.join(ARTIFACTS, "lung_benign_histo_1778056910909.png")),
    ("AI-Generated Adenocarcinoma",  os.path.join(ARTIFACTS, "lung_adenocarcinoma_histo_1778056926354.png")),
    ("AI-Generated SCC",            os.path.join(ARTIFACTS, "lung_scc_histo_1778056941662.png")),
    ("Real Benign (test set)",       r"data\processed\test\lung_benign\lungn12.jpeg"),
    ("Real Adenocarcinoma (test)",   r"data\processed\test\lung_aca\lungaca100.jpeg"),
    ("Real SCC (test set)",          r"data\processed\test\lung_scc\lungscc1008.jpeg"),
]

print(f"{'Image':42s} | {'Prediction':12s} | {'Conf':>6s} | {'Norm':>6s} | {'Entropy':>8s} | Status")
print("-" * 110)

for label, path in tests:
    ct = "image/png" if path.endswith(".png") else "image/jpeg"
    with open(path, "rb") as f:
        r = requests.post(
            "http://localhost:8000/predict",
            files={"file": (os.path.basename(path), f, ct)},
        )
    d = r.json()
    flag = "!! OOD !!" if d["is_ood"] else "IN-DIST"
    conf = f"{d['confidence']*100:.1f}%"
    norm = f"{d['feature_norm']:.1f}"
    ent = f"{d['entropy']:.4f}"
    pred = d["prediction"]
    print(f"{label:42s} | {pred:12s} | {conf:>6s} | {norm:>6s} | {ent:>8s} | {flag}")
    if d["ood_reason"]:
        print(f"  -> {d['ood_reason']}")
