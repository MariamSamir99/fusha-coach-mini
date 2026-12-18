"""Synthetic end-to-end test, explicitly never a real pretrained-model result."""
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import soundfile as sf
from member_b import run_baseline

def test_synthetic_artifact_contract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root=tmp_path/"raw"
    root.mkdir()
    rows=[]
    for idx,(word,tag,label,split) in enumerate([
        ("صباح","H+S",0,"train"),("صباح","H+S",1,"train"),
        ("نعم","",0,"val"),("نعم","",1,"val"),
        ("صباح","H+S",0,"test"),("صباح","H+S",1,"test")]):
        path=f"{idx}.wav"
        sf.write(root/path,np.sin(np.arange(3200)*.1),16000)
        rows.append(dict(audio_path=path,speaker_id=str(idx),split=split,label=label,text=word,contrast=tag))
    s=tmp_path/"splits.csv"
    pd.DataFrame(rows).to_csv(s,index=False)
    s.with_suffix(".csv.sha256").write_text(hashlib.sha256(s.read_bytes()).hexdigest())
    class FakeRecognizer:
        device="synthetic-test"
        vocab={"[PAD]":0,"H":1,"h":2,"S":3,"s":4,"a":5,"b":6,"aa":7,"n":8,"E":9,"m":10}
        blank=0
        def __init__(self,*args): pass
        def infer(self, audios):
            ids=[3,3,0,5,0,6,0,7,0,2,2]
            log=np.full((len(ids),len(self.vocab)),-5.)
            log[np.arange(len(ids)),ids]=5.
            return [log.copy() for _ in audios]
    monkeypatch.setattr(run_baseline,"Recognizer",FakeRecognizer)
    monkeypatch.setattr(sys,"argv",["run_baseline","--splits",str(s),"--audio-dir",str(root),
        "--out","private_test/features.parquet","--runs","private_test/baseline","--batch-size","2"])
    run_baseline.main()
    f=pd.read_parquet("private_test/features.parquet")
    p=pd.read_csv("private_test/baseline/preds.csv")
    report=json.loads(open("private_test/baseline/metrics.json").read())
    assert f.audio_path.tolist()==[r["audio_path"] for r in rows]==p.audio_path.tolist()
    assert list(f.columns)==["audio_path","speaker_id","split","label","contrast"]+run_baseline.FEATURES
    assert np.isfinite(f[run_baseline.FEATURES]).all().all()
    assert report["rows"]==6 and report["test_metrics_deferred"] and "test" not in report["splits"]
    assert set(report["splits"])=={"train","val"}
    t=pd.read_parquet("private_test/features_targets.parquet")
    pt=pd.read_csv("private_test/baseline/preds_targets.csv")
    # four H+S words give eight rows; the no-target word gives none
    assert len(t)==len(pt)==8 and sorted(t.contrast.unique())==["H","S"]
    assert (t.word_contrast=="H+S").all() and np.isfinite(t[run_baseline.FEATURES]).all().all()
    assert set(pt[pt.contrast=="H"].target_token)=={"H"} and set(pt[pt.contrast=="S"].target_token)=={"S"}
    assert report["rows_targets"]==8 and report["batch_size"]==2
