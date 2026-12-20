import argparse, json, time, statistics
from pathlib import Path
import torch
from .models import build_model

def measure(model, x, runs):
    model.eval()
    with torch.no_grad():
        for _ in range(15): model(x)
        samples=[]
        for _ in range(runs):
            t=time.perf_counter(); model(x); samples.append((time.perf_counter()-t)*1000)
    return {"runs":runs,"median_ms":statistics.median(samples),
            "p95_ms":sorted(samples)[int(.95*(len(samples)-1))],
            "mean_ms":statistics.mean(samples)}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--runs",type=int,default=120)
    args=p.parse_args()
    if args.runs < 100: raise SystemExit("Use at least 100 measured runs.")
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    fp=build_model(ck["model_name"],len(ck["classes"]),pretrained=False)
    fp.load_state_dict(ck["state_dict"]); fp.eval()
    x=torch.randn(1,3,224,224)
    fp_result=measure(fp,x,args.runs)
    quant=torch.quantization.quantize_dynamic(fp,{torch.nn.Linear},dtype=torch.qint8)
    q_result=measure(quant,x,args.runs)
    fp_path=Path(args.checkpoint); q_path=fp_path.with_name("dynamic_int8.pt")
    torch.save(quant.state_dict(),q_path)
    result={"hardware":"Fill in CPU model and operating system manually before reporting",
            "fp32":fp_result,"dynamic_int8":q_result,
            "size_bytes":{"fp32":fp_path.stat().st_size,"dynamic_int8":q_path.stat().st_size},
            "note":"Dynamic quantization only quantizes supported Linear layers; it is not equivalent to full INT8 conversion."}
    out=fp_path.parent/"benchmark.json"; out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
