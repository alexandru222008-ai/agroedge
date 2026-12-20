import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .data import ManifestDataset
from .models import build_model, SUPPORTED

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split", required=True); p.add_argument("--model", choices=SUPPORTED, required=True)
    p.add_argument("--epochs", type=int, default=15); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--seed", type=int, default=42)
    args=p.parse_args(); seed_all(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train=ManifestDataset(Path(args.split)/"manifest.json","train")
    val=ManifestDataset(Path(args.split)/"manifest.json","val")
    if not len(train) or not len(val): raise SystemExit("Train/validation split is empty.")
    tl=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0)
    vl=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=0)
    model=build_model(args.model,len(train.classes)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    loss_fn=nn.CrossEntropyLoss()
    out=Path("artifacts")/args.model; out.mkdir(parents=True,exist_ok=True)
    best=float("inf"); history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); total=0; correct=0; loss_sum=0
        for x,y in tl:
            x,y=x.to(device),y.to(device); opt.zero_grad()
            z=model(x); loss=loss_fn(z,y); loss.backward(); opt.step()
            loss_sum += loss.item()*len(y); correct += (z.argmax(1)==y).sum().item(); total += len(y)
        model.eval(); vloss=0; vn=0; vc=0
        with torch.no_grad():
            for x,y in vl:
                x,y=x.to(device),y.to(device); z=model(x)
                vloss += loss_fn(z,y).item()*len(y); vc += (z.argmax(1)==y).sum().item(); vn += len(y)
        row={"epoch":epoch,"train_loss":loss_sum/total,"train_accuracy":correct/total,
             "val_loss":vloss/vn,"val_accuracy":vc/vn}
        history.append(row); print(row)
        if row["val_loss"] < best:
            best=row["val_loss"]
            torch.save({"model_name":args.model,"state_dict":model.cpu().state_dict(),
                        "classes":train.classes,"seed":args.seed},out/"best.pt")
            model.to(device)
    (out/"classes.json").write_text(json.dumps(train.classes,indent=2))
    (out/"history.json").write_text(json.dumps(history,indent=2))
    print("Best validation loss:",best)
if __name__=="__main__": main()
