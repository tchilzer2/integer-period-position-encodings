"""
Adds ALiBi (Press, Smith and Lewis, 2022) as the encoding "alibi" to pe_experiment.py.

ALiBi adds no position vector. Instead each attention head subtracts a penalty that grows with the
distance between the two pieces (different slope per head), so nearby pieces count more. It was designed
specifically to help models cope with sequences longer than they trained on.

Use it exactly like the other encodings, e.g.
  python pe_alibi.py --task periodic_copy_coprime --pe alibi --seeds 5 --steps 2000 --offset-max 108 --out results_exp7a.csv
Bigger model (more layers and wider):  add  --d 128 --layers 4
"""
import torch, torch.nn.functional as F
import pe_experiment as P


class AlibiBlock(P.Block):
    def forward(self, x, pos):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        start = 2.0 ** (-8.0 / self.h)
        slopes = torch.tensor([start ** (i + 1) for i in range(self.h)], device=x.device, dtype=q.dtype)
        i = torch.arange(L, device=x.device)
        dist = (i[:, None] - i[None, :]).clamp(min=0).to(q.dtype)                # distance back in the row
        bias = -slopes[:, None, None] * dist[None]                              # (H, L, L)
        bias = bias.masked_fill((i[None, :] > i[:, None])[None], float("-inf"))  # causal: no looking ahead
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None])
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


_OrigGPT = P.TinyGPT


class GPTWithAlibi(_OrigGPT):
    def __init__(self, pe, d=64, layers=2, heads=4, seed=0):
        super().__init__(pe, d=d, layers=layers, heads=heads, seed=seed)
        if pe == "alibi":
            self.blocks = torch.nn.ModuleList([AlibiBlock(d, heads, False) for _ in range(layers)])


P.TinyGPT = GPTWithAlibi
if "alibi" not in P.ALL_PE:
    P.ALL_PE.append("alibi")

if __name__ == "__main__":
    P.main()
