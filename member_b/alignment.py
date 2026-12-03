"""CTC greedy decoding with frame spans and deterministic edit alignment."""
import numpy as np

def decode(logits, id2tok, blank):
    ids = np.asarray(logits).argmax(axis=-1)
    spans = []
    start = 0
    for end in range(1, len(ids)+1):
        if end == len(ids) or ids[end] != ids[start]:
            idx = int(ids[start])
            token = id2tok.get(idx, "[UNK]")
            if idx != blank and token not in {"|","[PAD]","<s>","</s>","sil"}:
                spans.append((token, start, end))
            start = end
    return spans

def align(ref, hyp):
    """Levenshtein alignment. Return (reference index, hypothesis index, operation)."""
    n,m=len(ref),len(hyp)
    dp=np.zeros((n+1,m+1),dtype=np.int32)
    dp[:,0]=np.arange(n+1); dp[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            dp[i,j]=min(dp[i-1,j]+1,dp[i,j-1]+1,dp[i-1,j-1]+(ref[i-1]!=hyp[j-1]))
    i,j=n,m; pairs=[]
    while i or j:
        if i and j and dp[i,j]==dp[i-1,j-1]+(ref[i-1]!=hyp[j-1]):
            pairs.append((i-1,j-1,"match" if ref[i-1]==hyp[j-1] else "sub")); i-=1; j-=1
        elif i and dp[i,j]==dp[i-1,j]+1:
            pairs.append((i-1,None,"del")); i-=1
        else:
            pairs.append((None,j-1,"ins")); j-=1
    return pairs[::-1], int(dp[n,m])
