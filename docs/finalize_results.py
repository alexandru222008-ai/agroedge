"""Render competition deliverables from actual completed full-run artifacts.

The script refuses missing/incomplete reports and never overwrites preliminary
results. Use only for verified full-data runs, not toy/placeholder fixtures.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib.pagesizes import A4, A0
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from render_research_paper import render, REG, BOLD

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")
NAMES = ("MobileNetV3-Small", "ResNet18", "EfficientNet-B0")
PALETTE = ("#18796b", "#a5c7be", "#27659b", "#d58b35")
MODES = ("PyTorch FP32", "Dynamic INT8", "ONNX FP32", "Static INT8")
GREEN, DARK, MUTED = "#163e39", "#18342f", "#536e66"

def load(path):
    if not path.is_file():
        raise ValueError(f"Required measured artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def check_timing(record):
    runs = record["runs"]
    values = record["samples_ms"]
    if not isinstance(runs, int) or runs < 120 or runs != len(values) or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("Latency must have >=120 finite, nonnegative raw measurements.")
    if not math.isclose(median(values), record["median_ms"], rel_tol=1e-7) or not math.isclose(sorted(values)[math.ceil(.95*runs)-1], record["p95_ms"], rel_tol=1e-7):
        raise ValueError("Median or p95 does not agree with saved raw timings.")
    return record

def collect(root, manifest):
    data = load(manifest)
    splits = data["splits"]
    classes = data["classes"]
    counts = {s:len(splits[s]) for s in ("train","val","test")}
    if len(classes) != 38 or counts["test"] != 10709 or counts["train"]+counts["val"] != 43306:
        raise ValueError(f"Expected full PlantVillage split (not preliminary): {counts}")
    groups = {s:{r["leaf_group"] for r in splits[s]} for s in counts}
    paths = {s:{r["path"] for r in splits[s]} for s in counts}
    for s in counts:
        if len(paths[s]) != counts[s] or {r["label"] for r in splits[s]} != set(classes):
            raise ValueError(f"Duplicate paths or missing class in {s}")
    for a,b in (("train","val"),("train","test"),("val","test")):
        if groups[a]&groups[b] or paths[a]&paths[b]:
            raise ValueError(f"Overlapping recorded groups/paths: {a}/{b}")
    rows = []
    for model in MODELS:
        p = root/model
        m,d,q = (load(p/name) for name in ("test_metrics.json","benchmark.json","static_int8_report.json"))
        history, cfg = load(p/"history.json"), load(p/"training_config.json")
        if m["classes"] != classes or m["test_count"] != counts["test"] or q["test_count"] != counts["test"] or cfg["model"] != model or len(history) != cfg["epochs"] or cfg["epochs"] < 8 or not cfg["training_augmentation"]:
            raise ValueError(f"Incomplete full-data protocol: {model}")
        if d["model"] != model or q["model"] != model or not all(d["test_evaluation"][k]["count"] == counts["test"] for k in ("fp32","dynamic_int8")):
            raise ValueError(f"Benchmark test population mismatch: {model}")
        if q["calibration"]["split"] != "train" or q["calibration"]["samples_used"] < 1:
            raise ValueError(f"Calibration was not recorded as training-only: {model}")
        matrix = np.asarray(m["confusion_matrix"])
        if matrix.shape != (38,38) or matrix.sum() != counts["test"] or (matrix < 0).any():
            raise ValueError(f"Invalid confusion matrix: {model}")
        f1 = np.mean(np.divide(2*np.diag(matrix), matrix.sum(0)+matrix.sum(1), out=np.zeros(38), where=(matrix.sum(0)+matrix.sum(1))>0))
        if not np.isclose(f1,m["macro_f1"]) or not np.isclose(np.trace(matrix)/matrix.sum(),m["accuracy"]):
            raise ValueError(f"Metrics disagree with confusion matrix: {model}")
        dt,qt=d["test_evaluation"],q["test_evaluation"]
        dl,ql=d["latency_on_held_out_leaf_images"],q["latency_on_held_out_leaf_images"]
        sizes=[d["state_dict_size_bytes"][k] for k in ("fp32","dynamic_int8")]+[q["model_size_bytes"][k] for k in ("fp32_onnx","static_int8_onnx")]
        f1s=[dt[k]["macro_f1"] for k in ("fp32","dynamic_int8")]+[qt[k]["macro_f1"] for k in ("fp32_onnx","static_int8_onnx")]
        for z in f1s:
            if not math.isfinite(z) or not 0<=z<=1: raise ValueError("Invalid F1")
        timings=[check_timing(dl[k]) for k in ("fp32","dynamic_int8")]+[check_timing(ql[k]) for k in ("fp32_onnx","static_int8_onnx")]
        if min(sizes)<=0: raise ValueError("Invalid serialized size")
        # H1 is a conjunction; partial positive outcomes do not count.
        drop=f1s[2]-f1s[3]
        supported=(sizes[3]<sizes[2] and timings[3]["median_ms"]<timings[2]["median_ms"] and abs(drop)<=.03)
        rows.append(dict(model=model,m=m,history=history,cfg=cfg,d=d,q=q,sizes=sizes,f1s=f1s,timings=timings,h1=supported,drop=drop))
    return data, counts, rows

def plots(rows, out):
    out.mkdir(parents=True,exist_ok=True)
    x=np.arange(3); width=.19
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,title,values,unit in [
        (axes[0,0],"Macro-F1",lambda r,i:r["f1s"][i],"Macro-F1"),
        (axes[0,1],"Serialized artifact size",lambda r,i:r["sizes"][i]/1e6,"MB (decimal)"),
        (axes[1,0],"Median inference latency",lambda r,i:r["timings"][i]["median_ms"],"ms"),
        (axes[1,1],"p95 inference latency",lambda r,i:r["timings"][i]["p95_ms"],"ms")]:
        for i,(label,color) in enumerate(zip(MODES,PALETTE)):
            ax.bar(x+(i-1.5)*width,[values(r,i) for r in rows],width,label=label,color=color)
        ax.set_title(title); ax.set_ylabel(unit); ax.set_xticks(x,NAMES,rotation=12); ax.grid(axis="y",alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=4,fontsize=10)
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/"precision_comparison.png",dpi=175);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for name,r,ax in zip(NAMES,rows,axes):
        h=r["history"]; ax.plot([a["epoch"] for a in h],[a["train_loss"] for a in h],label="Train")
        ax.plot([a["epoch"] for a in h],[a["val_loss"] for a in h],label="Validation")
        ax.set_title(name);ax.set_xlabel("Epoch");ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel("Cross-entropy");fig.tight_layout();fig.savefig(out/"loss_curves.png",dpi=175);plt.close(fig)
    for name,r in zip(NAMES,rows):
        matrix=np.asarray(r["m"]["confusion_matrix"])
        normalized=np.divide(matrix,matrix.sum(1)[:,None],out=np.zeros_like(matrix,dtype=float),where=matrix.sum(1)[:,None]>0)
        fig,ax=plt.subplots(figsize=(6.8,6.4)); im=ax.imshow(normalized,cmap="Greens",vmin=0,vmax=1)
        ax.set_title(f"{name}: row-normalized confusion"); ax.set_xlabel("Predicted class ID"); ax.set_ylabel("True class ID")
        ax.set_xticks(range(38),range(1,39),fontsize=5,rotation=90);ax.set_yticks(range(38),range(1,39),fontsize=5)
        fig.colorbar(im,ax=ax,label="Fraction of true class");fig.tight_layout();fig.savefig(out/(r["model"]+"_confusion.png"),dpi=180);plt.close(fig)
    (out/"class_key.txt").write_text("\n".join(f"{i}: {c}" for i,c in enumerate(rows[0]["m"]["classes"],1))+"\n")

def para(c,txt,x,top,w,size,leading=None,bold=False,color=DARK):
    p=Paragraph(escape(txt),ParagraphStyle("p",fontName=BOLD if bold else REG,fontSize=size,leading=leading or size*1.28,textColor=HexColor(color)))
    _,h=p.wrap(w,1e5);p.drawOn(c,x,top-h);return top-h

def title(c,txt,w,h,margin,size):
    c.setFillColor(HexColor(GREEN));c.rect(0,h-1.85*size,w,1.85*size,fill=1,stroke=0)
    para(c,txt,margin,h-.34*size,w-2*margin,size*0.66,bold=True,color="#ffffff")

def image(c,path,x,y,w,h):
    c.drawImage(str(path),x,y,w,h,preserveAspectRatio=True,anchor="c",mask="auto")

def render_docs(rows,counts,out,plotdir):
    out.mkdir(parents=True,exist_ok=True)
    best=max(rows,key=lambda r:r["m"]["macro_f1"]); bestname=NAMES[MODELS.index(best["model"])]
    win=best["m"]; ci=win["macro_f1_bootstrap_95_ci"]; h1s=", ".join(f"{n}: {'supported' if r['h1'] else 'not supported'}" for n,r in zip(NAMES,rows))
    result_text=f"Highest full-data macro-F1: {bestname}, {win['macro_f1']:.4f}, accuracy {win['accuracy']:.2%}, image-level 95% CI [{ci['lower_95']:.4f}, {ci['upper_95']:.4f}]. The 0.94 target was {'reached' if win['macro_f1']>=.94 else 'not reached'}."
    protocol=f"PlantVillage RGB: 38 classes, {counts['train']:,} training, {counts['val']:,} validation, {counts['test']:,} held-out test images. Recorded leaf groups separated; all architectures fine-tuned for {', '.join(str(r['cfg']['epochs']) for r in rows)} epochs respectively, with training-only augmentation. CPU timing used at least 120 measured inferences per precision variant."
    outcome=f"H1 (smaller ONNX artifact, faster median CPU inference and absolute macro-F1 difference <=0.03): {h1s}. This is a descriptive paired protocol, not a significance test."
    caveat="No independent Moldovan field validation or measured economic savings. Image bootstrap is not group-aware; serialized file size is not RAM usage. Dynamic INT8 is Linear-only. Static INT8 QDQ does not imply every operator is quantized. Runtime and hardware affect timing."
    economic="Hypothetical Moldova scenario: 10 ha × 650 MDL/ha, 8 hours × 37.28 MDL/h, assumed expert-approved 15% reduction: 676.76 MDL operating difference. At 0%: -298.24 MDL. These are published proxies, not measured savings."
    identity="Alexandru Arhirii | Orizont | Solo | Supervisor: Azamat Jauysh"
    detail=[]
    for n,r in zip(NAMES,rows):
        detail.append(f"{n}: FP32 / dynamic INT8 / ONNX FP32 / static INT8 macro-F1 = "+ " / ".join(f"{v:.4f}" for v in r["f1s"])+"; medians = "+ " / ".join(f"{v['median_ms']:.2f}" for v in r["timings"])+" ms; p95 = "+ " / ".join(f"{v['p95_ms']:.2f}" for v in r["timings"])+" ms.")
    w,h=A4; c=canvas.Canvas(str(out/"AgroEdge_Abstract.pdf"),pagesize=A4,pageCompression=1)
    for page,paragraphs in enumerate([
        [("Objective","Evaluate offline crop-leaf screening and precision/architecture trade-offs; not a diagnostic or treatment tool."),("Method",protocol),("Results",result_text),("CPU benchmarks: same variant order throughout"," ".join(detail))],
        [("Hypothesis H1",outcome),("Practical and economic relevance",economic),("Limitations",caveat),("Evidence and disclosure","See the measured reports, histories, manifest and plots in the run archive. ChatGPT assisted code and documentation. Student verification and oral defense are required. Dataset: Mohanty et al. (2016), doi:10.3389/fpls.2016.01419; economic sources: docs/ROI_METHOD.md.")]],1):
        y=para(c,"AgroEdge: offline AI-assisted crop-leaf screening",44,h-48,w-88,12,bold=True)-8
        y=para(c,identity,44,y,w-88,12)-17
        for heading,body in paragraphs:
            y=para(c,heading,44,y,w-88,12,bold=True)-4
            y=para(c,body,44,y,w-88,12,15)-14
        if y<48: raise ValueError("Abstract overflow")
        c.setFont("Helvetica",9);c.drawRightString(w-44,27,f"{page} / 2 | Full-data experiment");c.showPage()
    c.save()
    c=canvas.Canvas(str(out/"AgroEdge_Visual_Annex.pdf"),pagesize=A4,pageCompression=1)
    title(c,"AgroEdge | Full-data evidence",w,h,32,37)
    y=para(c,result_text,32,h-83,w-64,12,bold=True)
    image(c,plotdir/"precision_comparison.png",27,h-432,w-54,300)
    image(c,plotdir/"loss_curves.png",28,h-565,w-56,120)
    image(c,plotdir/(best["model"]+"_confusion.png"),24,40,265,235)
    para(c,outcome+" "+caveat,302,263,w-334,11)
    c.save()
    w,h=A0;c=canvas.Canvas(str(out/"AgroEdge_Poster_A0.pdf"),pagesize=A0,pageCompression=1)
    title(c,"AGROEDGE | Offline crop-leaf screening",w,h,90,112)
    y=para(c,identity,90,h-235,w-180,35,bold=True)-48
    col=(w-260)/3
    for i,(head,blocks) in enumerate([
        ("Research question and method",[protocol,"Compare PyTorch FP32 and dynamic INT8 separately from ONNX FP32 and static INT8.",result_text]),
        ("Measured model comparison",detail),
        ("Interpretation and economics",[outcome,economic,caveat,"AI-assisted research; student verification and oral defense required. Source & raw evidence: github.com/alexandru222008-ai/agroedge"]) ]):
        x0=90+i*(col+40);t=para(c,head,x0,y,col,38,bold=True)-24
        for b in blocks:t=para(c,b,x0,t,col,30,38)-26
        if t<h-1450: raise ValueError("Poster text overflow")
    image(c,plotdir/"precision_comparison.png",90,595,w-180,h-2000)
    image(c,plotdir/"loss_curves.png",90,110,(w-180)*.60,430)
    image(c,plotdir/(best["model"]+"_confusion.png"),w*.66,80,w*.31,490)
    c.save()
    # Keep preliminary paper intact; append the verified experiment as a dated supplement.
    paper=(ROOT/"docs/FULL_RESEARCH_PAPER.md").read_text()
    supplement="\n\n## Full-data experimental supplement (verified artifact checks)\n\n"+protocol+"\n\n"+result_text+"\n\n"+outcome+"\n\n"+"\n\n".join(detail)+"\n\n"
    for n,r in zip(NAMES,rows):
        report=r["m"]["classification_report"]
        supplement+=f"{n}: Tomato Target Spot recall {report['Tomato___Target_Spot']['recall']:.2%}; Tomato Early Blight recall {report['Tomato___Early_blight']['recall']:.2%}. Static INT8 artifact: {r['sizes'][3]:,} bytes versus {r['sizes'][2]:,} ONNX FP32 bytes; absolute macro-F1 change {abs(r['drop']):.4f}. Timing Ns: "+", ".join(str(t["runs"]) for t in r["timings"])+".\n\n"
    supplement += caveat+"\n\nThe preceding sections describe the historical preliminary study; this supplement records the later full-data measurements. The student and supervisor should verify logs and model files before submission.\n"
    (out/"FULL_RESEARCH_PAPER.md").write_text(paper+supplement)
    render(out/"FULL_RESEARCH_PAPER.md",out/"AgroEdge_Full_Research_Paper.pdf")
    pitch=f"""# AgroEdge — bilingual pitch (completed-run artifact values)

## English
Hello, I am Alexandru Arhirii from Orizont. AgroEdge investigates offline AI-assisted crop-leaf screening. {protocol} {result_text} I tested dynamic INT8 and static ONNX QDQ separately. {outcome} I recorded median and p95 latency from at least 120 inferences per variant. {economic} The app supports image screening and scouting records; it does not diagnose conditions or recommend treatment. {caveat} ChatGPT assisted development and documentation; I must independently verify and explain the code.

## Română
Bună ziua, sunt Alexandru Arhirii de la Orizont. AgroEdge examinează utilizarea inteligenței artificiale fără internet pentru monitorizarea frunzelor. Am comparat trei arhitecturi folosind 38 de clase PlantVillage, cu {counts['train']} imagini de antrenare, {counts['val']} de validare și {counts['test']} de testare. Cel mai mare macro-F1 a fost {win['macro_f1']:.4f}, pentru {bestname}, cu acuratețea de {win['accuracy']:.2%}. Am comparat cuantizarea dinamică și cea statică ONNX, măsurând mediana și percentila 95 din cel puțin 120 inferențe per variantă. Ipoteza H1 este susținută descriptiv pentru: {', '.join(n for n,r in zip(NAMES,rows) if r['h1']) or 'niciun model'}. Scenariul ipotetic de 10 hectare estimează o diferență operațională de 676,76 lei pentru o reducere presupusă de 15%, nu o economie măsurată. Aplicația nu oferă diagnostic sau tratament. Validarea independentă în fermele Moldovei rămâne necesară. ChatGPT a asistat elaborarea codului și documentației, iar eu trebuie să pot verifica și explica lucrul.
"""
    (out/"PITCH_3_MINUTES_DRAFT.md").write_text(pitch)
    (out/"FINAL_RESULTS.md").write_text("# Full-data measurements\n\n"+protocol+"\n\n"+result_text+"\n\n"+outcome+"\n\n"+"\n\n".join(detail)+"\n\n"+caveat+"\n")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--artifacts",required=True,type=Path)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    data,counts,rows=collect(a.artifacts,a.manifest)
    if a.output.resolve() in (ROOT/"results/preliminary", ROOT/"docs/deliverables"):
        raise ValueError("Use a separate full-run output directory.")
    out=a.output;plots(rows,out/"plots");render_docs(rows,counts,out,out/"plots")
    fields=["model","test_count","accuracy","macro_f1","ci_lower","ci_upper","h1_supported"]
    for k in ("fp32","dynamic_int8","onnx_fp32","static_int8"):
        fields.extend([k+"_macro_f1",k+"_size_bytes",k+"_runs",k+"_median_ms",k+"_p95_ms"])
    with (out/"model_comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            m=r["m"];ci=m["macro_f1_bootstrap_95_ci"]
            row=dict(model=r["model"],test_count=m["test_count"],accuracy=m["accuracy"],macro_f1=m["macro_f1"],ci_lower=ci["lower_95"],ci_upper=ci["upper_95"],h1_supported=r["h1"])
            for i,k in enumerate(("fp32","dynamic_int8","onnx_fp32","static_int8")):
                row.update({k+"_macro_f1":r["f1s"][i],k+"_size_bytes":r["sizes"][i],**{k+"_"+v:r["timings"][i][v] for v in ("runs","median_ms","p95_ms")}})
            w.writerow(row)
    log={"generated_utc":datetime.now(timezone.utc).isoformat(),"dataset_revision":data.get("dataset_revision"),"counts":counts,"models":[{"name":r["model"],"training_config":r["cfg"],"dynamic_hardware":r["d"]["hardware"],"static_hardware":r["q"]["hardware"],"h1_supported":r["h1"]} for r in rows],"note":"Automatically derived from measured artifacts; student must independently verify and date the logbook entry."}
    (out/"RUN_SUMMARY.json").write_text(json.dumps(log,indent=2))
    print(f"Rendered completed-run documents at {out}")

if __name__=="__main__":
    main()
