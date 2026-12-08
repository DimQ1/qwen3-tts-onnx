"""Stateful streaming export of the codec vocoder (codec_post_stream.onnx).

codec_post.onnx is stateless: every chunk is decoded together with 8 context latent frames, which are thrown away
afterwards. With chunks of 8 frames that doubles the cost of the most expensive graph. Every layer of the vocoder is
causal, so the exact alternative is to carry each convolution's input history from one chunk to the next:

  * causal Conv1d (left padding (k-1)*d): state = the last (k-1)*d input samples, Concat(state, x) -> Conv(pads 0);
  * causal ConvTranspose1d (kernel k, stride s, right trim k-s): state = the last ceil((k-s)/s) input frames;
    run on Concat(state, x), keep outputs [n_ctx*s, (n_ctx+S)*s). Those are final: later inputs only reach
    positions >= (n_ctx+S)*s, and zero initial state equals the one-shot zero padding (bias is added per output).
  * SnakeBeta, LayerNorm over channels, pointwise Linear: per time step, no state.

All states are flattened into one vector:  latent[1,1024,S], state[N] -> audio[1,S*1920], next_state[N].

  python export_codec_post_stream.py --tokenizer hf/Qwen3-TTS-Tokenizer-12Hz --out models/codec-12hz \
      --check-codes results/reference/ref_en_full.json
"""
import argparse, json, math, os, sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_codec_decoder  # noqa: E402,F401  (patches CausalConvNet padding for the one-shot reference)
from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as M  # noqa: E402


class StateCtx:
    """Hands out slices of the flat input state in call order and collects the new states."""
    def __init__(self):
        self.specs = []          # (channels, length) per stateful layer, discovered on a dry run
        self.flat = None
        self.pos = 0
        self.out = []
        self.dry = True

    def take(self, channels, length):
        if self.dry:
            self.specs.append((channels, length))
            return torch.zeros(1, channels, length)
        n = channels * length
        s = self.flat[self.pos:self.pos + n].reshape(1, channels, length)
        self.pos += n
        return s

    def put(self, t):
        self.out.append(t.reshape(-1))


CTX = StateCtx()


def conv_forward(self, x):
    if self.padding == 0:
        return self.conv(x)
    st = CTX.take(self.conv.in_channels, self.padding)
    full = torch.cat([st, x], dim=2)
    CTX.put(full[:, :, -self.padding:])
    return self.conv(full)


def trans_forward(self, x):
    s = self.conv.stride[0]
    n_ctx = math.ceil(self.right_pad / s) if self.right_pad > 0 else 0
    S = x.shape[2]
    if n_ctx == 0:
        return self.conv(x)
    st = CTX.take(self.conv.in_channels, n_ctx)
    full = torch.cat([st, x], dim=2)
    CTX.put(full[:, :, -n_ctx:])
    y = self.conv(full)
    return y[:, :, n_ctx * s: n_ctx * s + S * s]


class PostStream(nn.Module):
    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, latent, state):
        CTX.flat, CTX.pos, CTX.out, CTX.dry = state, 0, [], False
        h = latent
        for blocks in self.dec.upsample:
            for b in blocks:
                h = b(h)
        for b in self.dec.decoder:
            h = b(h)
        return h.clamp(min=-1, max=1)[:, 0], torch.cat(CTX.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=24)
    ap.add_argument("--check-codes")
    a = ap.parse_args()
    m = M.Qwen3TTSTokenizerV2Model.from_pretrained(a.tokenizer, attn_implementation="eager").eval().float()
    dec = m.decoder
    dec.config._attn_implementation = "eager"

    # reference latents (one-shot) need the original forwards; keep them before patching
    orig_conv, orig_trans = M.Qwen3TTSTokenizerV2CausalConvNet.forward, M.Qwen3TTSTokenizerV2CausalTransConvNet.forward
    M.Qwen3TTSTokenizerV2CausalConvNet.forward = conv_forward
    M.Qwen3TTSTokenizerV2CausalTransConvNet.forward = trans_forward
    post = PostStream(dec).eval()

    # dry run to discover the state layout
    CTX.dry, CTX.specs = True, []
    with torch.no_grad():
        h = torch.zeros(1, 1024, 2)
        for blocks in dec.upsample:
            for b in blocks:
                h = b(h)
        for b in dec.decoder:
            h = b(h)
    specs = list(CTX.specs)
    N = sum(c * l for c, l in specs)
    print(f"{len(specs)} stateful layers, state size {N} floats ({N * 4 / 1e6:.2f} MB)")

    T = torch.export.Dim("T", min=1, max=4096)
    with torch.no_grad():
        prog = torch.onnx.export(post, (torch.randn(1, 1024, 4), torch.zeros(N)), dynamo=True, opset_version=a.opset,
                                 input_names=["latent", "state"], output_names=["audio", "next_state"],
                                 dynamic_shapes={"latent": {2: T}, "state": None}, optimize=True)
    path = os.path.join(a.out, "codec_post_stream.onnx")
    prog.save(path)
    cfg_path = os.path.join(a.out, "codec_stream.json")
    cfg = json.load(open(cfg_path))
    cfg["post_state_size"] = int(N)
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    print("written", path)

    if a.check_codes:
        import onnxruntime as ort
        M.Qwen3TTSTokenizerV2CausalConvNet.forward = orig_conv
        M.Qwen3TTSTokenizerV2CausalTransConvNet.forward = orig_trans
        codes = np.array(json.load(open(a.check_codes, encoding="utf-8"))["codes"]).T[None].astype(np.int64)
        with torch.no_grad():
            full = dec(torch.from_numpy(codes))[0, 0].numpy()
        L, H, hd = cfg["layers"], cfg["heads"], cfg["head_dim"]
        sp = ort.InferenceSession(os.path.join(a.out, "codec_pre.onnx"), providers=["CPUExecutionProvider"])
        so = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        Tn = codes.shape[2]
        emb = np.zeros((1, 512, 2), np.float32)
        pk = np.zeros((L, 1, H, 0, hd), np.float32); pv = pk.copy()
        state = np.zeros(N, np.float32)
        out, st, k, sizes = [], 0, 0, [1, 2, 3, 5, 8, 13]
        while st < Tn:
            en = min(Tn, st + sizes[min(k, len(sizes) - 1)]); k += 1
            lat, emb, pk, pv = sp.run(None, {"codes": codes[:, :, st:en], "prev_embed": emb, "past_key": pk, "past_value": pv,
                                             "start_pos": np.array(st, np.int64)})
            y, state = so.run(None, {"latent": lat, "state": state})
            out.append(y[0])
            st = en
        y = np.concatenate(out)
        err = y - full
        print(f"stateful streaming (chunks 1..13) vs one-shot torch: len {len(y)} vs {len(full)}, max|diff| {np.abs(err).max():.2e}, "
              f"SNR {10 * np.log10((full ** 2).sum() / max((err ** 2).sum(), 1e-20)):.1f} dB")


if __name__ == "__main__":
    main()
