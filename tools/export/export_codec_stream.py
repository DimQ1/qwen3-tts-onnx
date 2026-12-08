"""Exact streaming export of the Qwen3-TTS-Tokenizer-12Hz decoder as two graphs.

  codec_pre.onnx  (stateful, O(new frames)):
      codes[1,16,S], prev_embed[1,512,2], past_key/past_value[L,1,H,P,64], start_pos[]
        -> latent[1,1024,S], next_embed[1,512,2], present_key/present_value[L,1,H,min(P+S,71),64]
      RVQ dequantization + causal pre_conv (2-frame state) + the 8-layer sliding-window (72) transformer
      with its own KV cache, trimmed in-graph to the last 71 positions.
  codec_post.onnx (stateless):
      latent[1,1024,T] -> audio[1,T*1920]
      upsampler + vocoder convs; all causal with a receptive field of 8 frames, so decoding
      [8 context latents + new latents] and dropping the context reproduces the one-shot decode exactly.

Plain chunked decoding of codes needs 72 frames of context to be exact (the attention window); this split
needs a KV cache for the cheap transformer and only 8 latent frames for the expensive conv stack.
"""
import argparse, os, json
import numpy as np
import torch
import torch.nn as nn
import onnx
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_codec_decoder import DecoderWrapper  # noqa: E402  (also patches CausalConvNet padding)
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class PreStream(nn.Module):
    def __init__(self, w: DecoderWrapper):
        super().__init__()
        self.w = w
        d = w.dec
        self.t = d.pre_transformer
        cfg = d.config
        self.window = cfg.sliding_window
        self.nh = cfg.num_attention_heads
        self.hd = cfg.head_dim
        self.inv_freq = self.t.rotary_emb.inv_freq

    def forward(self, codes, prev_embed, past_key, past_value, start_pos):
        w, d = self.w, self.w.dec
        q = d.quantizer
        n1 = w.first.shape[0]
        e1 = sum(nn.functional.embedding(codes[:, i], w.first[i]) for i in range(n1)).transpose(1, 2)
        e2 = sum(nn.functional.embedding(codes[:, n1 + i], w.rest[i]) for i in range(w.rest.shape[0])).transpose(1, 2)
        emb = q.rvq_first.output_proj(e1) + q.rvq_rest.output_proj(e2)          # [1,512,S]
        S = emb.shape[2]
        full = torch.cat([prev_embed, emb], dim=2)                               # [1,512,S+2]
        conv = d.pre_conv.conv(full)                                             # k=3, no padding: exactly S outputs
        next_embed = full[:, :, -2:]
        h = self.t.input_proj(conv.transpose(1, 2))                              # [1,S,512]

        P = past_key.shape[3]
        qpos = start_pos + torch.arange(S, dtype=torch.int64)
        kpos = torch.cat([start_pos - P + torch.arange(P, dtype=torch.int64), qpos])
        freqs = qpos[:, None].float() * self.inv_freq[None, :]
        emb_r = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb_r.cos()[None, None], emb_r.sin()[None, None]              # [1,1,S,hd]
        diff = qpos[:, None] - kpos[None, :]
        mask = torch.where((diff >= 0) & (diff < self.window), 0.0, float("-inf"))[None, None]
        keep = self.window - 1
        pk, pv = [], []
        for li, layer in enumerate(self.t.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            qs = a.q_proj(x).view(1, S, self.nh, self.hd).transpose(1, 2)
            ks = a.k_proj(x).view(1, S, self.nh, self.hd).transpose(1, 2)
            vs = a.v_proj(x).view(1, S, self.nh, self.hd).transpose(1, 2)
            qs = qs * cos + rotate_half(qs) * sin
            ks = ks * cos + rotate_half(ks) * sin
            K = torch.cat([past_key[li], ks], dim=2)
            V = torch.cat([past_value[li], vs], dim=2)
            att = torch.softmax(qs @ K.transpose(2, 3) * (self.hd ** -0.5) + mask, dim=-1) @ V
            att = a.o_proj(att.transpose(1, 2).reshape(1, S, -1))
            h = h + layer.self_attn_layer_scale(att)
            h = h + layer.mlp_layer_scale(layer.mlp(layer.post_attention_layernorm(h)))
            pk.append(K[:, :, -keep:]); pv.append(V[:, :, -keep:])
        latent = self.t.output_proj(self.t.norm(h)).transpose(1, 2)              # [1,1024,S]
        return latent, next_embed, torch.stack(pk), torch.stack(pv)


class Post(nn.Module):
    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, latent):
        h = latent
        for blocks in self.dec.upsample:
            for b in blocks:
                h = b(h)
        for b in self.dec.decoder:
            h = b(h)
        return h.clamp(min=-1, max=1)[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=24)
    ap.add_argument("--check-codes", help="ref_*.json with codes for an exactness check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = Qwen3TTSTokenizerV2Model.from_pretrained(a.tokenizer, attn_implementation="eager").eval().float()
    dec = m.decoder
    dec.config._attn_implementation = "eager"
    w = DecoderWrapper(dec).eval()
    pre, post = PreStream(w).eval(), Post(dec).eval()
    L, H, hd = len(dec.pre_transformer.layers), dec.config.num_attention_heads, dec.config.head_dim

    S0, P0 = 4, 5
    ex_pre = (torch.randint(0, 2048, (1, 16, S0)), torch.zeros(1, 512, 2), torch.zeros(L, 1, H, P0, hd), torch.zeros(L, 1, H, P0, hd),
              torch.tensor(P0, dtype=torch.int64))
    S = torch.export.Dim("S", min=1, max=1024)
    P = torch.export.Dim("P", min=0, max=71)
    with torch.no_grad():
        prog = torch.onnx.export(pre, ex_pre, dynamo=True, opset_version=a.opset,
                                 input_names=["codes", "prev_embed", "past_key", "past_value", "start_pos"],
                                 output_names=["latent", "next_embed", "present_key", "present_value"],
                                 dynamic_shapes={"codes": {2: S}, "prev_embed": None, "past_key": {3: P}, "past_value": {3: P}, "start_pos": None},
                                 optimize=True)
        prog.save(os.path.join(a.out, "codec_pre.onnx"))
        T = torch.export.Dim("T", min=1, max=4096)
        prog = torch.onnx.export(post, (torch.randn(1, 1024, 12),), dynamo=True, opset_version=a.opset,
                                 input_names=["latent"], output_names=["audio"], dynamic_shapes={"latent": {2: T}}, optimize=True)
        prog.save(os.path.join(a.out, "codec_post.onnx"))
    for g in ("codec_pre.onnx", "codec_post.onnx"):
        mm = onnx.load(os.path.join(a.out, g))
        print(g, "opset", {o.domain or "ai.onnx": o.version for o in mm.opset_import}, "nodes", len(mm.graph.node))

    json.dump({"samples_per_frame": int(dec.total_upsample), "sample_rate": 24000, "sliding_window": int(dec.config.sliding_window),
               "kv_keep": int(dec.config.sliding_window - 1), "layers": L, "heads": H, "head_dim": hd, "embed_dim": 512,
               "latent_dim": 1024, "post_context_frames": 8, "opset": a.opset},
              open(os.path.join(a.out, "codec_stream.json"), "w"), indent=2)

    if a.check_codes:
        import onnxruntime as ort
        codes = np.array(json.load(open(a.check_codes, encoding="utf-8"))["codes"]).T[None].astype(np.int64)
        sp = ort.InferenceSession(os.path.join(a.out, "codec_pre.onnx"), providers=["CPUExecutionProvider"])
        so = ort.InferenceSession(os.path.join(a.out, "codec_post.onnx"), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            full = dec(torch.from_numpy(codes))[0, 0].numpy()
        Tn = codes.shape[2]
        emb = np.zeros((1, 512, 2), np.float32)
        pk = np.zeros((L, 1, H, 0, hd), np.float32); pv = pk.copy()
        lat_hist = np.zeros((1, 1024, 0), np.float32)
        out = []; st = 0; sizes = [1, 2, 3, 5, 8, 13]
        k = 0
        while st < Tn:
            en = min(Tn, st + sizes[min(k, len(sizes) - 1)]); k += 1
            lat, emb, pk, pv = sp.run(None, {"codes": codes[:, :, st:en], "prev_embed": emb, "past_key": pk, "past_value": pv,
                                             "start_pos": np.array(st, np.int64)})
            ctx = lat_hist[:, :, -8:]
            y = so.run(None, {"latent": np.concatenate([ctx, lat], 2)})[0][0]
            out.append(y[ctx.shape[2] * 1920:])
            lat_hist = np.concatenate([lat_hist, lat], 2)[:, :, -8:]
            st = en
        y = np.concatenate(out)
        err = y - full
        print(f"streaming (variable chunks 1..13) vs one-shot torch decode: len {len(y)} vs {len(full)}, "
              f"max|diff| {np.abs(err).max():.2e}, SNR {10*np.log10((full**2).sum()/max((err**2).sum(),1e-20)):.1f} dB")


if __name__ == "__main__":
    main()
