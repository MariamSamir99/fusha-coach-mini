"""Verify actual output contract against the frozen split, no test score."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
from .extract_features import FEATURES

def main():
    path=Path("data/splits.csv")
    raw=path.read_bytes()
    expected=Path("data/splits.csv.sha256").read_text().strip()
    assert expected in [hashlib.sha256(raw).hexdigest(),hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest()]
    split=pd.read_csv(path,keep_default_na=False,dtype={"speaker_id":str})
    ft=pd.read_parquet("data/features.parquet")
    pr=pd.read_csv("runs/baseline/preds.csv",keep_default_na=False,dtype={"speaker_id":str})
    cols=["audio_path","speaker_id","split","label","contrast"]
    assert len(ft)==len(pr)==len(split)==4841
    assert ft.audio_path.is_unique and pr.audio_path.is_unique
    for col in cols:
        assert ft[col].astype(str).tolist()==split[col].astype(str).tolist()==pr[col].astype(str).tolist(),col
    assert list(ft.columns)==cols+FEATURES
    assert np.isfinite(ft[FEATURES].to_numpy()).all()
    assert set(pr.pred)<= {0,1} and pr.p_mis.between(0,1).all()
    for col in ["p_correct","p_competitor","max_confidence","mean_neighbour_confidence","rel_position"]:
        assert ft[col].between(0,1+1e-7).all(),col
    assert np.allclose(ft.margin,ft.p_correct-ft.p_competitor)
    assert np.allclose(ft.ratio,ft.p_correct/(ft.p_competitor+1e-8))
    report=json.loads(Path("runs/baseline/metrics.json").read_text())
    assert report["rows"]==len(ft) and report["split_sha256"]==expected
    assert report["test_metrics_deferred"] and "test" not in report["splits"]
    assert report["device"] in ("cpu","cuda")
    print("PASS: frozen split, 4,841 rows, metadata, 16 finite features, baseline predictions and held-out test policy.")
if __name__=="__main__":
    main()
