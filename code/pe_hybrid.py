"""
Experiment 9 (replaces the cycle-count-at-input idea): clock phase at the INPUT + distance in ATTENTION.
All three new encodings give the model the same prime_clock phase numbers at the input (your clock, unchanged).
They differ only in how distance is measured inside attention:
  clock_alibi     : plain ALiBi distance penalty                      (Option 1: hybrid)
  clock_lap       : penalty = slope * P * floor(distance / P), one plane's period P per head, taken from
                    your periods (6,18,28,108 spread across the 4 heads)    (Option 2: your lap-count distance)
  clock_lap_rand  : same staircase, but periods are random draws in 5..120 (CONTROL: do your periods matter?)
Reference rows already in your results: prime_clock (phase only), alibi (distance only).
Staircase size is matched to ALiBi (slope*P*laps ~ slope*distance), so only the 'whole laps' shape differs.
"""
import random, torch, torch.nn.functional as F
import pe_experiment as P
import pe_alibi

NEW = ["clock_alibi", "clock_lap", "clock_lap_rand"]
_gp = P.get_periods
P.get_periods = lambda pe, seed: _gp("prime_clock", seed) if pe in NEW else _gp(pe, seed)


class LapBlock(P.Block):
    def __init__(self, d, h, rope, lap_periods=None):
        super().__init__(d, h, rope)
        self.lap = lap_periods                                   # None = plain ALiBi distance

    def forward(self, x, pos):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        start = 2.0 ** (-8.0 / self.h)
        slopes = torch.tensor([start ** (i + 1) for i in range(self.h)], device=x.device, dtype=q.dtype)
        i = torch.arange(L, device=x.device)
        dist = (i[:, None] - i[None, :]).clamp(min=0).to(q.dtype)
        if self.lap is None:
            eff = dist[None].expand(self.h, L, L)
        else:
            per = torch.tensor(self.lap, device=x.device, dtype=q.dtype)[:, None, None]
            eff = per * torch.floor(dist[None] / per)
        bias = -slopes[:, None, None] * eff
        bias = bias.masked_fill((i[None, :] > i[:, None])[None], float("-inf"))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None])
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


def spread(periods, H):
    s = sorted(periods)
    return [s[round(h * (len(s) - 1) / max(H - 1, 1))] for h in range(H)]


_Base = P.TinyGPT
class HybridGPT(_Base):
    def __init__(self, pe, d=64, layers=2, heads=4, seed=0):
        super().__init__(pe, d=d, layers=layers, heads=heads, seed=seed)
        if pe in NEW:
            if pe == "clock_alibi":
                lap = None
            elif pe == "clock_lap":
                lap = spread(P.PRIME_PERIODS, heads)
            else:
                r = random.Random(3000 + seed)
                lap = spread([r.randint(5, 120) for _ in P.PRIME_PERIODS], heads)
            self.lap_periods = lap
            self.blocks = torch.nn.ModuleList([LapBlock(d, heads, False, lap) for _ in range(layers)])

P.TinyGPT = HybridGPT
P.ALL_PE = list(P.ALL_PE) + [n for n in NEW if n not in P.ALL_PE]
if __name__ == "__main__":
    P.main()
