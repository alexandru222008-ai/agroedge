import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from .data import ManifestDataset
from .models import build_model

def main():
    p=argparse.ArgumentParser(); p.add_argument("--split",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--batch-size",type=int,default=32); args=p.parse_args()
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    ds=ManifestDataset(Path(args.split)/"manifest.json","test")
    if not len(ds): raise SystemExit("Test split is empty.")
    model=build_model(ck["model_name"],len(ck["classes"]),pretrained=False)
    model.load_state_dict(ck["state_dict"]); model.eval()
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False)
    ys=[]; ps=[]
    with torch.no_grad():
        for x,y in loader:
            pred=model(x).argmax(1).tolist(); ps.extend(pred); ys.extend(y.tolist())
    labels=list(range(len(ck["classes"])))
    result={"accuracy":accuracy_score(ys,ps),"macro_f1":f1_score(ys,ps,average="macro"),
            "confusion_matrix":confusion_matrix(ys,ps,labels=labels).tolist(),
            "classification_report":classification_report(ys,ps,labels=labels,target_names=ck["classes"],zero_division=0,output_dict=True),
            "test_count":len(ys),"classes":ck["classes"]}
    out=Path(args.checkpoint).parent/"test_metrics.json"
    out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
