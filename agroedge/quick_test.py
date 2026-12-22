"""Fast preliminary transfer-learning experiment on a stratified PlantVillage subset.

Uses the existing, group-separated manifest. Fits only the final classifier on
frozen ImageNet features; never mixes training, validation and test partitions.
Does not replace full fine-tuning or field validation.
"""
import argparse
import csv
import json
import random
import shutil
import statistics
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from .models import build_model, SUPPORTED
from .data import ManifestDataset

def sample_manifest(source, caps, seed):
    raw = json.loads(Path(source).read_text())
    classes = raw["classes"]
    rng = random.Random(seed)
    chosen = {}
    for split, cap in caps.items():
        rows = raw["splits"][split]
        subset = []
        for label in classes:
            pool = [r for r in rows if r["label"] == label]
            if not pool:
                raise ValueError(f"Missing class {label} in {split}")
            subset.extend(rng.sample(pool, min(cap, len(pool))))
        rng.shuffle(subset)
        chosen[split] = subset
    # The source notebook records leaf groups for all images.
    group_sets = {s:{r["leaf_group"] for r in rows} for s,rows in chosen.items()}
    for a,b in [("train","val"),("train","test"),("val","test")]:
        assert not group_sets[a] & group_sets[b], f"Group overlap: {a}/{b}"
    return {**raw, "splits":chosen, "preliminary":True, "sampling_seed":seed}

def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

def extract_features(model, loader, device, split):
    xs, ys = [], []
    model.eval()
    with torch.inference_mode():
        for i, (x,y) in enumerate(loader, 1):
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(x)
            xs.append(z.float().cpu())
            ys.append(y)
            if i == 1 or i % 10 == 0 or i == len(loader):
                print(f"  {split}: batch {i}/{len(loader)}", flush=True)
    # Clone outside inference mode so autograd can save the feature tensor.
    return torch.cat(xs).clone(), torch.cat(ys).clone()

def metrics(ys, preds, classes):
    labels = list(range(len(classes)))
    return {"accuracy":float(accuracy_score(ys,preds)),
            "macro_f1":float(f1_score(ys,preds,labels=labels,average="macro",zero_division=0)),
            "test_count":len(ys), "classes":classes,
            "confusion_matrix":confusion_matrix(ys,preds,labels=labels).tolist(),
            "classification_report":classification_report(ys,preds,labels=labels,target_names=classes,zero_division=0,output_dict=True)}

def cpu_bench(model, dataset, classes, path):
    torch.set_num_threads(1)
    model.cpu().eval()
    # quantize_dynamic is limited to Linear layers, not full-network INT8.
    qmodel = torch.ao.quantization.quantize_dynamic(model,{nn.Linear},dtype=torch.qint8)
    test_loader = DataLoader(dataset,batch_size=16,shuffle=False,num_workers=0)
    ys, fp, qi = [], [], []
    with torch.inference_mode():
        for x,y in test_loader:
            ys.extend(y.tolist())
            fp.extend(model(x).argmax(1).tolist())
            qi.extend(qmodel(x).argmax(1).tolist())
    labels = list(range(len(classes)))
    def score(p):
        return {"accuracy":float(accuracy_score(ys,p)),
                "macro_f1":float(f1_score(ys,p,labels=labels,average="macro",zero_division=0))}
    # Benchmark latency using 30 observed images and one CPU thread.
    count = min(30,len(dataset))
    inputs = [dataset[i*len(dataset)//count][0].unsqueeze(0) for i in range(count)]
    def latency(m):
        with torch.inference_mode():
            for x in inputs[:5]: m(x)
            times = []
            for x in inputs:
                start = time.perf_counter()
                m(x)
                times.append((time.perf_counter()-start)*1000)
        return statistics.median(times)
    fp_path, q_path = path/"fp32_state_dict.pt",path/"dynamic_int8_state_dict.pt"
    torch.save(model.state_dict(),fp_path)
    torch.save(qmodel.state_dict(),q_path)
    report = {"method":"Preliminary CPU dynamic INT8, Linear layers only",
              "test_count":len(ys),"latency_image_count":count,"cpu_threads":1,
              "fp32":{**score(fp),"median_ms":latency(model),"size_bytes":fp_path.stat().st_size},
              "dynamic_int8":{**score(qi),"median_ms":latency(qmodel),"size_bytes":q_path.stat().st_size}}
    fp_path.unlink()  # Full precision best.pt is already included.
    save_json(path/"benchmark.json",report)
    print("  CPU benchmark complete",flush=True)
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",default="/content/agroedge_data/splits/manifest.json")
    parser.add_argument("--output",default="/content/AgroEdge_preliminary")
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--train-per-class",type=int,default=48)
    parser.add_argument("--val-per-class",type=int,default=12)
    parser.add_argument("--test-per-class",type=int,default=16)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--skip-benchmark",action="store_true")
    args = parser.parse_args()
    if min(args.epochs,args.train_per_class,args.val_per_class,args.test_per_class)<1:
        parser.error("Epochs and per-class limits must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable the T4 GPU runtime before running")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    root = Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    manifest = sample_manifest(args.manifest,{"train":args.train_per_class,"val":args.val_per_class,"test":args.test_per_class},args.seed)
    manifest_path = root/"manifest.json"
    save_json(manifest_path,manifest)
    classes = manifest["classes"]
    datasets = {s:ManifestDataset(manifest_path,s,augment=False) for s in ("train","val","test")}
    config = {"experiment":"Preliminary frozen-backbone transfer learning; stratified subset",
              "seed":args.seed,"epochs":args.epochs,"model_selection":"minimum validation loss",
              "pretrained":True,"gpu":torch.cuda.get_device_name(0),"torch_version":torch.__version__,
              "class_counts":{s:dict(Counter(r["label"] for r in rows)) for s,rows in manifest["splits"].items()},
              "limitations":"Not full training, population-weighted evaluation, full INT8, or independent field validation."}
    save_json(root/"experiment.json",config)
    print("Samples:",{s:len(d) for s,d in datasets.items()},flush=True)
    loaders = {s:DataLoader(d,batch_size=64,shuffle=False,num_workers=2,pin_memory=True) for s,d in datasets.items()}
    summary = []
    for name in SUPPORTED:
        start = time.perf_counter()
        path = root/name
        path.mkdir(exist_ok=True)
        print(f"\n=== {name} ===",flush=True)
        model = build_model(name,len(classes),pretrained=True).to(device)
        for parameter in model.parameters(): parameter.requires_grad_(False)
        if name=="resnet18":
            head=model.fc
            model.fc=nn.Identity()
        else:
            head=model.classifier[-1]
            model.classifier[-1]=nn.Identity()
        head.requires_grad_(True)
        tx,ty=extract_features(model,loaders["train"],device,"train")
        vx,vy=extract_features(model,loaders["val"],device,"validation")
        tx,ty,vx,vy=[t.to(device) for t in (tx,ty,vx,vy)]
        opt=torch.optim.AdamW(head.parameters(),lr=0.003)
        loss=nn.CrossEntropyLoss()
        history=[]
        best=float("inf")
        for epoch in range(1,args.epochs+1):
            head.train()
            for indices in torch.randperm(len(tx),device=device).split(64):
                opt.zero_grad(set_to_none=True)
                loss(head(tx[indices]),ty[indices]).backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                tr=head(tx); va=head(vx)
                row={"epoch":epoch,"train_loss":loss(tr,ty).item(),"val_loss":loss(va,vy).item(),
                     "train_accuracy":(tr.argmax(1)==ty).float().mean().item(),
                     "val_accuracy":(va.argmax(1)==vy).float().mean().item()}
            history.append(row)
            print(row,flush=True)
            if row["val_loss"]<best:
                best=row["val_loss"]
                best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        head.load_state_dict(best_state)
        if name=="resnet18": model.fc=head
        else: model.classifier[-1]=head
        model.eval()
        torch.save({"model_name":name,"classes":classes,"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"seed":args.seed,"preliminary":True},path/"best.pt")
        save_json(path/"history.json",history)
        ys,preds=[],[]
        with torch.inference_mode():
            for x,y in loaders["test"]:
                preds.extend(model(x.to(device,non_blocking=True)).argmax(1).cpu().tolist())
                ys.extend(y.tolist())
        result=metrics(ys,preds,classes)
        save_json(path/"test_metrics.json",result)
        row={"model":name,"test_count":result["test_count"],"accuracy":result["accuracy"],"macro_f1":result["macro_f1"]}
        print("  TEST:",row,flush=True)
        if not args.skip_benchmark:
            try:
                bench=cpu_bench(model,datasets["test"],classes,path)
                for k,v in bench.items():
                    if k in ("fp32","dynamic_int8"):
                        row.update({k+"_"+metric:value for metric,value in v.items()})
            except Exception as exc:
                row["benchmark_warning"]=str(exc)
                print("  Benchmark failed (test results saved):",exc,flush=True)
        row["elapsed_seconds"]=round(time.perf_counter()-start,2)
        summary.append(row)
        save_json(root/"comparison.json",summary)
        fields=sorted({k for r in summary for k in r})
        with (root/"comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(summary)
        # Recoverable archive after every model, not only after the final one.
        output=shutil.make_archive(str(root),"zip",root)
        print("Saved:",output,flush=True)
        del model,head,tx,ty,vx,vy
        torch.cuda.empty_cache()
    print("PRELIMINARY EXPERIMENT COMPLETE:",str(root)+".zip",flush=True)

if __name__=="__main__":
    main()
