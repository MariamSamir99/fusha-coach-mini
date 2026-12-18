"""Run frozen model inference once, with resumable private logits cache.
Default metrics train/val only. Final held-out metric requires --final-test.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,precision_score,recall_score,confusion_matrix
from .preprocess import preprocess
from .phonemes import canonical
from .model import Recognizer, MODEL_ID, REVISION
from .extract_features import FEATURES,features_from_logits

def metrics(df):
    y=df.label.to_numpy(); p=df.pred.to_numpy()
    return dict(n=len(df),macro_f1=float(f1_score(y,p,labels=[0,1],average="macro",zero_division=0)),
      precision=precision_score(y,p,labels=[0,1],average=None,zero_division=0).tolist(),
      recall=recall_score(y,p,labels=[0,1],average=None,zero_division=0).tolist(),
      confusion_matrix=confusion_matrix(y,p,labels=[0,1]).tolist(),
      PER=float(df.phone_edits.sum()/max(1,df.ref_phones.sum())),
      per_note="Canonical-reference phone edit rate; not annotated actual-pronunciation PER.")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--splits",default="data/splits.csv"); ap.add_argument("--audio-dir",default="data/raw")
    ap.add_argument("--out",default="data/features.parquet"); ap.add_argument("--runs",default="runs/baseline")
    ap.add_argument("--batch-size",type=int,default=8); ap.add_argument("--device",default="auto")
    ap.add_argument("--limit",type=int,default=0); ap.add_argument("--final-test",action="store_true")
    args=ap.parse_args()
    if args.limit and (args.out=="data/features.parquet" or args.runs=="runs/baseline"):
        ap.error("Smoke runs must specify distinct --out and --runs.")
    s=Path(args.splits); digest=hashlib.sha256(s.read_bytes()).hexdigest()
    # Git checkout on Windows may use CRLF; compare canonical LF bytes.
    normalized=hashlib.sha256(s.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    expected=s.with_suffix(".csv.sha256")
    if expected.exists() and expected.read_text().strip() not in (digest,normalized):
        raise RuntimeError("Frozen split hash mismatch")
    # record the hash that matched the frozen value (the committed file has CRLF line ends)
    split_hash=expected.read_text().strip() if expected.exists() else normalized
    df=pd.read_csv(s,keep_default_na=False,dtype={"audio_path":str,"speaker_id":str})
    assert df.audio_path.is_unique and set(df.label)=={0,1}
    for word in df.text.unique(): canonical(word)
    if args.limit: df=df.iloc[:args.limit].copy()
    root=Path(args.audio_dir)
    missing=[p for p in df.audio_path if not (root/p).is_file()]
    if missing: raise FileNotFoundError(f"{len(missing)} missing audio files; first: {missing[:3]}")
    rec=Recognizer(args.device)
    print("device",rec.device,"target vocab",{t:rec.vocab[t] for t in "HhSs"},flush=True)
    pre_hash=hashlib.sha256(Path(__file__).with_name("preprocess.py").read_bytes()).hexdigest()[:12]
    # Padding in a batch changes the logits slightly; the demo runs one clip at a time,
    # so the cache is keyed by batch size and the reported numbers use --batch-size 1.
    cache=Path("data/_logits")/REVISION[:12]/(pre_hash+"_"+rec.device+"_fp32_bs"+str(args.batch_size))
    cache.mkdir(parents=True,exist_ok=True)
    rows=[]; preds=[]; rows_t=[]; preds_t=[]; timings=[]; processed=0
    start=time.perf_counter()
    for k in range(0,len(df),args.batch_size):
        batch=df.iloc[k:k+args.batch_size]
        audio=[preprocess(root/p) for p in batch.audio_path]
        paths=[cache/(hashlib.sha256((str(p)+"|"+hashlib.sha256((root/p).read_bytes()).hexdigest()).encode()).hexdigest()+".npy") for p in batch.audio_path]
        ix=[i for i,p in enumerate(paths) if not p.exists()]
        if ix:
            t=time.perf_counter()
            logs=rec.infer([audio[i] for i in ix]); timings.extend([(time.perf_counter()-t)/len(ix)]*len(ix))
            for i,log in zip(ix,logs):
                tmp=paths[i].with_suffix(".tmp.npy"); np.save(tmp,log); tmp.replace(paths[i])
        for (_,r),a,p in zip(batch.iterrows(),audio,paths):
            log=np.load(p)
            f,q=features_from_logits(a,r.text,log,rec.vocab,rec.blank)
            meta={c:r[c] for c in ["audio_path","speaker_id","split","label","contrast"]}
            rows.append({**meta,**f}); preds.append({**meta,**q})
            # One row per (utterance, contrast): H+S words give an H row and an S row,
            # each judged on its own target phone (docs/decisions.md, 2026-11-26 and 2026-12-18).
            for c in [x for x in str(r.contrast).split("+") if x]:
                ft,qt=features_from_logits(a,r.text,log,rec.vocab,rec.blank,contrast=c)
                mt={**meta,"contrast":c,"word_contrast":r.contrast,"text":r.text}
                rows_t.append({**mt,**ft}); preds_t.append({**mt,**qt})
        processed+=len(batch)
        if k==0 or processed%128<args.batch_size or processed==len(df):
            print(f"{processed}/{len(df)} ({time.perf_counter()-start:.1f}s)",flush=True)
    ft=pd.DataFrame(rows); pr=pd.DataFrame(preds)
    assert ft.audio_path.tolist()==df.audio_path.tolist()
    assert np.isfinite(ft[FEATURES].to_numpy()).all()
    tcols=["audio_path","speaker_id","split","label","contrast","word_contrast","text"]
    ftt=pd.DataFrame(rows_t,columns=tcols+FEATURES) if rows_t else pd.DataFrame(columns=tcols+FEATURES)
    prt=pd.DataFrame(preds_t)
    assert len(ftt)==sum(len([x for x in str(c).split("+") if x]) for c in df.contrast)
    assert np.isfinite(ftt[FEATURES].to_numpy(dtype=float)).all()
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    runs=Path(args.runs); runs.mkdir(parents=True,exist_ok=True)
    ft.to_parquet(out,index=False)
    ftt.to_parquet(out.with_name(out.stem+"_targets"+out.suffix),index=False)
    pr.to_csv(runs/"preds.csv",index=False,encoding="utf-8")
    prt.to_csv(runs/"preds_targets.csv",index=False,encoding="utf-8")
    report={"model":MODEL_ID,"revision":REVISION,"split_sha256":split_hash,"rows":len(ft),
            "device":rec.device,"classes":[0,1],"scope":"word-level proxy; no phoneme-level labels",
            "batch_size":args.batch_size,"rows_targets":len(ftt),
            "inference_new_clips":len(timings),"inference_mean_sec":float(np.mean(timings)) if timings else None,
            "inference_p95_sec":float(np.quantile(timings,.95)) if timings else None,"splits":{}}
    for sp in ["train","val"]+(["test"] if args.final_test else []):
        sub=pr[pr.split==sp]
        if len(sub):
            report["splits"][sp]=metrics(sub)
            report["splits"][sp]["per_contrast"]={c:metrics(sub[sub.contrast.str.contains(c,regex=False)]) for c in ["H","S"] if sub.contrast.str.contains(c,regex=False).any()}
            subt=prt[prt.split==sp] if len(prt) else prt
            report["splits"][sp]["per_target"]={c:metrics(subt[subt.contrast==c]) for c in ["H","S"] if len(subt) and (subt.contrast==c).any()}
    report["test_metrics_deferred"]=not args.final_test
    if "val" in report["splits"]:
        report["primary_split"]="val"
        report.update({k:v for k,v in report["splits"]["val"].items() if k not in ("n",)})
    (runs/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Wrote",out,runs,flush=True)
if __name__=="__main__":
    main()
