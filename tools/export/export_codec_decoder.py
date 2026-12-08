"""Exports the Qwen3-TTS-Tokenizer-12Hz decoder (16 codebooks @12.5 Hz -> 24 kHz PCM) to ONNX.

The decoder is fully causal (causal convs, right-trimmed transposed convs, causal sliding-window transformer),
so streaming is done by decoding [left_context + new frames] and dropping the context samples - the same scheme
as the official chunked_decode. The graph takes a dynamic number of frames.

The wrapper re-implements the pre-transformer forward with an explicit causal+sliding-window mask so the HF
mask/cache machinery (vmap, DynamicCache) never reaches the exporter.
"""
import argparse, json, os, time, math
import numpy as np
import torch
import torch.nn as nn
import onnx

from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Model, Qwen3TTSTokenizerV2CausalConvNet)


def _no_extra_pad(self, x):  # every CausalConvNet in the decoder has stride 1 -> extra padding is always 0
    assert self.stride == 1
    return 0


Qwen3TTSTokenizerV2CausalConvNet._get_extra_padding_for_conv1d = _no_extra_pad


class DecoderWrapper(nn.Module):
    def __init__(self, dec):
        super().__init__()
        self.dec = dec
        self.window = dec.config.sliding_window
        # fold RVQ codebooks: embedding = embedding_sum / cluster_usage, project_out is Identity
        q = dec.quantizer
        self.first = nn.Parameter(torch.stack([l._codebook.embedding_sum / l._codebook.cluster_usage.clamp(min=l._codebook.epsilon)[:, None]
                                               for l in q.rvq_first.vq.layers]), requires_grad=False)
        self.rest = nn.Parameter(torch.stack([l._codebook.embedding_sum / l._codebook.cluster_usage.clamp(min=l._codebook.epsilon)[:, None]
                                              for l in q.rvq_rest.vq.layers]), requires_grad=False)

    def forward(self, codes):  # codes: [1, 16, T] int64
        q = self.dec.quantizer
        n1 = self.first.shape[0]
        # sum of codebook vectors per group: [1, D, T]
        e1 = sum(nn.functional.embedding(codes[:, i], self.first[i]) for i in range(n1)).transpose(1, 2)
        e2 = sum(nn.functional.embedding(codes[:, n1 + i], self.rest[i]) for i in range(self.rest.shape[0])).transpose(1, 2)
        hidden = q.rvq_first.output_proj(e1) + q.rvq_rest.output_proj(e2)
        hidden = self.dec.pre_conv(hidden).transpose(1, 2)
        t = self.dec.pre_transformer
        h = t.input_proj(hidden)
        T = h.shape[1]
        pos = torch.arange(T, device=h.device)
        cos, sin = t.rotary_emb(h, pos[None])
        i = pos[:, None]; j = pos[None, :]
        allowed = (j <= i) & (i - j < self.window)
        mask = torch.where(allowed, 0.0, float("-inf"))[None, None].to(h.dtype)
        for layer in t.layers:
            h = layer(h, attention_mask=mask, position_embeddings=(cos, sin))
        h = t.output_proj(t.norm(h)).permute(0, 2, 1)
        for blocks in self.dec.upsample:
            for block in blocks:
                h = block(h)
        for block in self.dec.decoder:
            h = block(h)
        return h.clamp(min=-1, max=1)[:, 0]  # [1, T*1920]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="speech_tokenizer folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = Qwen3TTSTokenizerV2Model.from_pretrained(a.tokenizer, attn_implementation="eager").eval().float()
    dec = model.decoder
    dec.config._attn_implementation = "eager"
    for l in dec.pre_transformer.layers:
        l.self_attn.config._attn_implementation = "eager"
    w = DecoderWrapper(dec).eval()

    torch.manual_seed(0)
    codes = torch.randint(0, 2048, (1, 16, 40))
    with torch.no_grad():
        ref = dec(codes)[:, 0]
        got = w(codes)
    print("wrapper vs original max abs diff:", (ref - got).abs().max().item())

    path = os.path.join(a.out, "codec_decoder.onnx")
    T = torch.export.Dim("frames", min=1, max=4096)
    with torch.no_grad():
        prog = torch.onnx.export(w, (codes,), dynamo=True, opset_version=a.opset, input_names=["codes"],
                                 output_names=["audio"], dynamic_shapes={"codes": {2: T}}, optimize=True, external_data=False)
    prog.save(path)
    m = onnx.load(path)
    print("opset:", {o.domain or "ai.onnx": o.version for o in m.opset_import}, "nodes:", len(m.graph.node))
    import collections
    print(collections.Counter(n.op_type for n in m.graph.node).most_common(25))

    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for n in (40, 7):
        c = torch.randint(0, 2048, (1, 16, n))
        with torch.no_grad():
            r = dec(c)[:, 0].numpy()
        o = s.run(None, {"codes": c.numpy()})[0]
        print(f"ORT vs torch frames={n}: max abs diff {np.abs(o - r).max():.2e} shape {o.shape}")
    json.dump({"samples_per_frame": int(dec.total_upsample), "sample_rate": 24000, "sliding_window": w.window,
               "opset": a.opset}, open(os.path.join(a.out, "codec_decoder.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
