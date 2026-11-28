"""
Experiment 12: integer-period clocks INSIDE attention (rotary form), against standard RoPE and Resonance RoPE.

In rotary form, query and key are rotated pair-by-pair at angle 2*pi*pos/wavelength. The attention score between
positions t and s is then a SUM of independent per-pair terms, each depending only on (t-s) mod wavelength.
So with integer wavelengths, no unseen combination of phases can arise, unlike the additive clocks of
experiments 1-11, where one shared linear layer mixes all clocks.

Head size 16 -> 8 rotary pairs. Variants (wavelengths listed; 0 = pair left unrotated):
  rope           standard RoPE, base 10000: wavelength_i = 2*pi*10000^(i/8)
  rope_res       Resonance RoPE (Wang et al., ACL Findings 2024): the standard wavelengths rounded to integers
  rope_geo6      6 geometric NON-integer wavelengths 4..256 (the sin_lin periods) + 2 unrotated pairs
  rope_geo6_int  the same 6 rounded to integers + 2 unrotated pairs
  rope_prime     6, 16, 18, 28, 60, 108  (p-1 for planes 7, 17, 19, 29, 61, 109) + 2 unrotated pairs
  rope_smooth    6 random divisors of 15,120 in 5..120 (drawn per seed) + 2 unrotated pairs
  rope_randint   6 random integers in 5..120 (drawn per seed) + 2 unrotated pairs

  python pe_exp12.py --task periodic_copy_coprime --pe rope,rope_prime --seeds 5 --steps 2000 --out r.csv
"""
import math, random
import torch
import pe_exp11 as E11                 # memory-safe evaluation, run_one with steps-to-.90
import pe_experiment as P

P.TEST_LENS[:] = [64, 128, 256, 512, 1024]
P.MAX_LEN = 1024
HALF = 8
ROPE_PE = ["rope_res", "rope_geo6", "rope_geo6_int", "rope_prime", "rope_smooth", "rope_randint"]


def wavelengths(pe, seed, half=HALF):
    std = [2 * math.pi * 10000 ** (i / half) for i in range(half)]
    geo = [4 * (256 / 4) ** (i / 5) for i in range(6)]
    pad = [0] * (half - 6)
    if pe == "rope":
        return std
    if pe == "rope_res":
        return [float(round(w)) for w in std]
    if pe == "rope_geo6":
        return geo + pad
    if pe == "rope_geo6_int":
        return [float(round(w)) for w in geo] + pad
    if pe == "rope_prime":
        return [6.0, 16.0, 18.0, 28.0, 60.0, 108.0] + pad
    if pe == "rope_smooth":
        divs = [n for n in range(5, 121) if 15120 % n == 0]
        return sorted(float(x) for x in random.Random(4000 + seed).sample(divs, 6)) + pad
    if pe == "rope_randint":
        r = random.Random(5000 + seed)
        return sorted(float(r.randint(5, 120)) for _ in range(6)) + pad
    raise ValueError(pe)


def apply_rope_w(x, pos, wl):                                  # wl: tensor (half,), 0 = unrotated
    half = x.shape[-1] // 2
    om = torch.where(wl > 0, 2 * math.pi / wl.clamp(min=1e-9), torch.zeros_like(wl))
    ang = pos[:, None, :, None].float() * om
    cos, sin = torch.cos(ang), torch.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RotBlock(P.Block):
    def __init__(self, d, h, wl):
        super().__init__(d, h, False)
        self.register_buffer("wl", torch.tensor(wl, dtype=torch.float32), persistent=False)

    def forward(self, x, pos):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = apply_rope_w(q, pos, self.wl), apply_rope_w(k, pos, self.wl)
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


_Base = P.TinyGPT
class RotGPT(_Base):
    def __init__(self, pe, d=64, layers=2, heads=4, seed=0):
        super().__init__(pe, d=d, layers=layers, heads=heads, seed=seed)
        if pe in ROPE_PE or pe == "rope":
            wl = wavelengths(pe, seed, (d // heads) // 2)
            self.rope_wavelengths = wl
            self.blocks = torch.nn.ModuleList([RotBlock(d, heads, wl) for _ in range(layers)])
P.TinyGPT = RotGPT
for n in ROPE_PE:
    if n not in P.ALL_PE:
        P.ALL_PE.append(n)

_run = E11.run_one
def run_one(task, pe, seed, steps, device, d, layers, batch, offset_max=0):
    rows = _run(task, pe, seed, steps, device, d, layers, batch, offset_max)
    torch.manual_seed(seed); random.seed(seed)
    wl = P.TinyGPT(pe, d=d, layers=layers, seed=seed).__dict__.get("rope_wavelengths")
    for r in rows:
        r["rope_wavelengths"] = " ".join(str(round(w, 2)) for w in wl) if wl else ""
    return rows
P.run_one = run_one

if __name__ == "__main__":
    torch.set_num_threads(int(__import__("os").environ.get("PE_THREADS", "2")))
    P.main()
