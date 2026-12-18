"""Reusable feature computation. Run as module to generate the feature table."""
import numpy as np
from scipy.special import softmax
from .phonemes import canonical, normalize, TARGET, VOWELS
from .alignment import align, decode

FEATURES = ["p_correct","p_competitor","margin","ratio","max_confidence","entropy",
"mean_neighbour_confidence","align_ok","n_del","n_ins","n_sub","target_frames",
"rel_position","duration_sec","num_frames","energy"]

# Target tokens judged for each contrast (Halabi-style model tokens).
CONTRAST_TOKENS = {"H": {"H", "h"}, "S": {"S", "s"}}

def features_from_logits(audio, text, logits, vocab, blank, contrast=None):
    """One row per utterance, or per (utterance, contrast) when contrast is "H" or "S".
    No label or split is accepted by this function."""
    id2tok={v:k for k,v in vocab.items()}
    ref=canonical(text)
    spans=decode(logits,id2tok,blank)
    hyp=[normalize(s[0]) for s in spans]
    pairs, edits=align(ref,hyp)
    # Vowel-insensitive alignment for target localization, not full PER.
    ri=[i for i,t in enumerate(ref) if t not in VOWELS and t != "<"]
    hi=[i for i,t in enumerate(hyp) if t not in VOWELS and t != "<"]
    cp, cedits=align([ref[i] for i in ri],[hyp[i] for i in hi])
    mapping={ri[i]:(hi[j] if j is not None else None,op) for i,j,op in cp if i is not None}
    probs=softmax(np.asarray(logits,dtype=np.float64),axis=1)
    groups={}
    for token, idx in vocab.items():
        if idx<probs.shape[1] and token not in {"[PAD]","[UNK]","|","<s>","</s>","sil"}:
            groups.setdefault(normalize(token),[]).append(idx)
    def posterior(token, segment):
        return float(segment[:,groups[token]].sum(axis=1).mean()) if token in groups else 0.
    targets=[i for i in ri if ref[i] in TARGET]
    if contrast is not None:
        if contrast not in CONTRAST_TOKENS:
            raise ValueError(f"Unknown contrast {contrast!r}; use one of {sorted(CONTRAST_TOKENS)}")
        targets=[i for i in targets if ref[i] in CONTRAST_TOKENS[contrast]]
        if not targets:
            raise ValueError(f"{text!r} has no {contrast} target phone")
    candidates=targets or ri or list(range(len(ref)))
    results=[]
    for i in candidates:
        j,op=mapping.get(i,(None,"del"))
        if j is None:
            # No observed span: use nearest aligned neighbor gap, not a fabricated perfect match.
            left=[spans[k][2] for r,(k,_) in mapping.items() if r<i and k is not None]
            right=[spans[k][1] for r,(k,_) in mapping.items() if r>i and k is not None]
            lo=max(left,default=0); end=min(right,default=len(probs))
            if end<=lo:
                lo=min(max(lo-1,0),len(probs)-1); end=lo+1
            frames=0
        else:
            _,lo,end=spans[j]; frames=end-lo
        segment=probs[lo:end]
        pc=posterior(ref[i],segment)
        if ref[i] in TARGET:
            comp=posterior(TARGET[ref[i]],segment)
        else:
            comp=max((posterior(t,segment) for t in groups if t!=ref[i] and t not in VOWELS),default=0.)
        neighbors=[posterior(hyp[k],probs[spans[k][1]:spans[k][2]]) for k in range(len(spans)) if j is not None and abs(k-j)==1]
        local=[o for r,k,o in cp if r is not None and abs(ri[r]-i)<=1]
        local_ins=sum(o=="ins" and k is not None and j is not None and abs(hi[k]-j)<=1 for r,k,o in cp)
        f=dict(p_correct=pc,p_competitor=comp,margin=pc-comp,ratio=pc/(comp+1e-8),
          max_confidence=float(segment.max(axis=1).mean()),
          entropy=float((-segment*np.log(np.maximum(segment,1e-12))).sum(axis=1).mean()),
          mean_neighbour_confidence=float(np.mean(neighbors)) if neighbors else 0.,
          align_ok=int(j is not None),n_del=local.count("del"),n_ins=local_ins,n_sub=local.count("sub"),
          target_frames=frames,rel_position=i/max(1,len(ref)-1),
          duration_sec=len(audio)/16000,num_frames=len(probs),energy=float(np.mean(np.square(audio))))
        results.append((f,op,i,lo,end))
    # Worst acoustic margin; fixed tie-break. H+S retains one word-level row.
    f,_,chosen,c_lo,c_end=min(results,key=lambda r:(r[0]["margin"],r[2]))
    mismatch=any(r[1]!="match" for r in results) if targets else bool(cedits)
    return f,dict(pred=int(mismatch),p_mis=float(1-f["p_correct"]),abstain=0,
        canonical=" ".join(ref),decoded=" ".join(hyp),phone_edits=edits,ref_phones=len(ref),
        target_token=ref[chosen],target_present=int(bool(targets)),consonant_edits=cedits,
        target_frame_start=int(c_lo),target_frame_end=int(c_end))

def main():
    from .run_baseline import main as run
    run()
if __name__=="__main__":
    main()
