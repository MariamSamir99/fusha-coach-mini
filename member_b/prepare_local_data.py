"""Download pinned corpus for private pipeline bring-up and verify frozen rows.
Do not redistribute audio, metadata, logits or derived rows. No licence declared.
"""
import argparse, hashlib, subprocess, sys
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download
DATASET="MON3EMPASHA/arabic_mispronunciation_dataset"
DATA_REVISION="9c9e430926f8815aabdb52a3c26e537e6ec9d683"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--parquet",default="data/_download/arabic_md.parquet")
    args=p.parse_args()
    parquet=Path(args.parquet)
    if not parquet.exists():
        import shutil
        parquet.parent.mkdir(parents=True,exist_ok=True)
        src=hf_hub_download(DATASET,"data/train-00000-of-00001.parquet",repo_type="dataset",revision=DATA_REVISION)
        shutil.copyfile(src,parquet)
    subprocess.run([sys.executable,"member_a/prepare_dataset.py","--parquet",str(parquet)],check=True)
    split=Path("data/splits.csv")
    expected=Path("data/splits.csv.sha256").read_text().strip()
    raw=split.read_bytes()
    assert expected in (hashlib.sha256(raw).hexdigest(),hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest())
    a=pd.read_csv("data/annotations.csv",keep_default_na=False,dtype={"speaker_id":str})
    s=pd.read_csv(split,keep_default_na=False,dtype={"speaker_id":str})
    assert s.audio_path.is_unique and a.audio_path.is_unique
    joined=s.merge(a,on="audio_path",how="left",suffixes=("_split","_data"),validate="one_to_one")
    for col in ("speaker_id","text","label","contrast"):
        assert (joined[col+"_split"]==joined[col+"_data"]).all(), f"{col} differs from frozen split"
    missing=[x for x in s.audio_path if not (Path("data/raw")/x).is_file() or (Path("data/raw")/x).stat().st_size==0]
    assert not missing, missing[:10]
    print(f"Verified {len(s)} audio files against frozen split ({expected})")
if __name__=="__main__":
    main()
