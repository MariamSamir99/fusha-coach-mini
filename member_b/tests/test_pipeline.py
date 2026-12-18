import numpy as np
import soundfile as sf
from member_b.preprocess import preprocess
from member_b.phonemes import canonical, normalize
from member_b.alignment import align,decode
from member_b.extract_features import FEATURES,features_from_logits

def test_preprocess(tmp_path):
    p=tmp_path/"stereo.wav"
    x=np.sin(np.arange(8000)*.1)*.3
    sf.write(p,np.column_stack([x,x]),8000)
    a=preprocess(p)
    assert a.ndim==1 and len(a)==16000 and np.isclose(abs(a).max(),1)

def test_alignment():
    assert align(["S","a","H"],["s","a","H"])[1]==1
    assert align(["H"],[])[0]==[(0,None,"del")]
    assert normalize("SS")=="S" and normalize("ss")=="s"

def test_decode_and_features():
    vocab={"[PAD]":0,"H":1,"h":2,"S":3,"s":4,"a":5,"b":6,"aa":7,"[UNK]":8}
    ids=[3,3,0,5,0,6,0,7,0,2,2]
    logits=np.full((len(ids),len(vocab)),-5.)
    logits[np.arange(len(ids)),ids]=5.
    f,p=features_from_logits(np.ones(3200),"صباح",logits,vocab,0)
    assert p["pred"]==1 and p["target_token"]=="H"
    assert f["p_competitor"]>f["p_correct"]
    assert np.isfinite([f[k] for k in FEATURES]).all()
    assert len(decode(logits,{v:k for k,v in vocab.items()},0))==5

def test_no_target_and_deletion():
    vocab={"[PAD]":0,"H":1,"h":2,"S":3,"s":4,"n":5,"a":6,"E":7,"m":8}
    logits=np.zeros((10,len(vocab))); logits[:,0]=10
    f,p=features_from_logits(np.ones(1600),"نعم",logits,vocab,0)
    assert p["target_present"]==0 and p["pred"]==1 and f["align_ok"]==0
    assert np.isfinite([f[k] for k in FEATURES]).all()

def test_contrast_selects_its_own_target():
    vocab={"[PAD]":0,"H":1,"h":2,"S":3,"s":4,"a":5,"b":6,"aa":7,"[UNK]":8}
    ids=[3,3,0,5,0,6,0,7,0,2,2]   # S a b aa h: S is right, H was said as h
    logits=np.full((len(ids),len(vocab)),-5.)
    logits[np.arange(len(ids)),ids]=5.
    fh,ph=features_from_logits(np.ones(3200),"صباح",logits,vocab,0,contrast="H")
    fs,ps=features_from_logits(np.ones(3200),"صباح",logits,vocab,0,contrast="S")
    assert ph["target_token"]=="H" and ph["pred"]==1
    assert ps["target_token"]=="S" and ps["pred"]==0
    assert fs["p_correct"]>fs["p_competitor"] and fh["p_competitor"]>fh["p_correct"]
    assert 0<=ps["target_frame_start"]<ps["target_frame_end"]<=len(ids)
    import pytest
    with pytest.raises(ValueError):
        features_from_logits(np.ones(3200),"نعم",logits,vocab,0,contrast="H")
