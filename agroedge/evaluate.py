import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from .data import ManifestDataset
from .models import build_model

def bootstrap_macro_f1_ci(y_true, y_pred, labels, repeats=2000, seed=42):
    """Percentile bootstrap over test images; not cluster-aware by plant/plot."""
    if repeats < 100:
        raise ValueError("Use at least 100 bootstrap resamples.")
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    values = np.empty(repeats, dtype=float)
    for i in range(repeats):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        values[i] = f1_score(y_true[idx], y_pred[idx], labels=labels,
                             average="macro", zero_division=0)
    low, high = np.percentile(values, [2.5, 97.5])
    return {"lower_95": float(low), "upper_95": float(high),
            "resamples": repeats, "method": "percentile bootstrap over test images",
            "limitation": "Not cluster-aware; if images share plants/plots, use group bootstrap."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    ds=ManifestDataset(Path(args.split)/"manifest.json","test")
    if not len(ds): raise SystemExit("Test split is empty.")
    model=build_model(ck["model_name"],len(ck["classes"]),pretrained=False)
    model.load_state_dict(ck["state_dict"]); model.eval()
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False)
    ys=[]; ps=[]
    with torch.inference_mode():
        for x,y in loader:
            ps.extend(model(x).argmax(1).tolist()); ys.extend(y.tolist())
    labels=list(range(len(ck["classes"])))
    result={"accuracy":accuracy_score(ys,ps),
      "macro_f1":f1_score(ys,ps,average="macro",zero_division=0),
      "macro_f1_bootstrap_95_ci":bootstrap_macro_f1_ci(ys,ps,labels,args.bootstrap,args.seed),
      "confusion_matrix":confusion_matrix(ys,ps,labels=labels).tolist(),
      "classification_report":classification_report(ys,ps,labels=labels,target_names=ck["classes"],zero_division=0,output_dict=True),
      "test_count":len(ys),"classes":ck["classes"],
      "sampling_note":"Bootstrap resamples test images; it does not correct for multiple images from the same plant or plot."}
    out=Path(args.checkpoint).parent/"test_metrics.json"
    out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
