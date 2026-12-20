"""Build a comparison table from real evaluation artifacts; missing values stay blank."""
import argparse,csv,json
from pathlib import Path
MODELS=("mobilenet_v3_small","resnet18","efficientnet_b0")
def main():
 p=argparse.ArgumentParser();p.add_argument("--artifacts",default="artifacts");a=p.parse_args();root=Path(a.artifacts);rows=[]
 for name in MODELS:
  d=root/name;mp=d/"test_metrics.json";bp=d/"benchmark.json"
  m=json.loads(mp.read_text()) if mp.exists() else {};b=json.loads(bp.read_text()) if bp.exists() else {}
  fp=b.get("fp32",{});q=b.get("dynamic_int8",{});sz=b.get("state_dict_size_bytes",{})
  rows.append({"model":name,"test_count":m.get("test_count",""),"accuracy":m.get("accuracy",""),"macro_f1":m.get("macro_f1",""),"fp32_size_bytes":sz.get("fp32",""),"dynamic_quantized_size_bytes":sz.get("dynamic_int8",""),"fp32_median_ms":fp.get("median_ms",""),"dynamic_quantized_median_ms":q.get("median_ms",""),"size_reduction_percent":b.get("size_reduction_percent","")})
 out=root/"model_comparison.csv";root.mkdir(parents=True,exist_ok=True)
 with out.open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(f"Wrote {out}; blank cells mean an experiment has not been run.")
if __name__=="__main__":main()
