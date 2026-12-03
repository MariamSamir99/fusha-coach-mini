"""Pinned frozen CTC recognizer. Explicit feature extractor for v3 checkpoint."""
import json
MODEL_ID="MostafaMaroof/wav2vec2-arabic-phoneme-asr"
REVISION="9c2bc0bc8a8eff1bbd1ea529cfedd9e6da95eefc"

class Recognizer:
    def __init__(self, device="auto"):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor
        self.torch=torch
        self.device=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
        if self.device=="cpu":
            torch.set_num_threads(min(6,torch.get_num_threads()))
        def config(name):
            with open(hf_hub_download(MODEL_ID,name,revision=REVISION),encoding="utf-8") as f:
                return json.load(f)
        cfg=config("processor_config.json")["feature_extractor"]
        cfg.pop("feature_extractor_type",None)
        self.processor=Wav2Vec2FeatureExtractor(**cfg)
        assert self.processor.sampling_rate==16000
        self.vocab=config("vocab.json")
        self.vocab.update(config("added_tokens.json"))
        self.model=Wav2Vec2ForCTC.from_pretrained(MODEL_ID,revision=REVISION).eval().to(self.device)
        self.model.requires_grad_(False)
        missing=set("HhSs")-self.vocab.keys()
        if missing:
            raise RuntimeError(f"Missing target tokens: {missing}")
        self.id2tok={v:k for k,v in self.vocab.items()}
        self.blank=self.model.config.pad_token_id
        assert self.blank==self.vocab["[PAD]"]
    def infer(self, audios):
        torch=self.torch
        inputs=self.processor(audios,sampling_rate=16000,return_tensors="pt",padding=True,return_attention_mask=True)
        inputs={k:v.to(self.device) for k,v in inputs.items()}
        with torch.inference_mode():
            # Use FP32 on both CPU and GPU to avoid a precision mismatch with the demo.
            logits=self.model(**inputs).logits
            lengths=self.model._get_feat_extract_output_lengths(inputs["attention_mask"].sum(-1)).tolist()
        out=[logits[i,:int(n)].float().cpu().numpy() for i,n in enumerate(lengths)]
        if any(len(a)==0 for a in out):
            raise RuntimeError("Model returned no acoustic frames")
        return out
