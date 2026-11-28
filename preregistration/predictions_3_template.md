# Predictions for experiment 3: is it the periods' structure or the reptend primes?

Written 2026-11-19 (12:07 PM), BEFORE running experiment 3. Not to be edited afterward.

Note on origin: these are Claude's baseline guesses; Thomas adopted them (or replace any line with
your own gut call, and say so here).

Background: in experiment 2 (random start offsets), prime\_clock led on periodic\_copy at length 256
(0.950 +/- 0.006 vs sin\_lin 0.922 +/- 0.016, sinusoidal 0.912 +/- 0.008, random\_clock 0.772 +/- 0.057).
Open question: prime\_clock's periods (6,18,108,16,28,60) all divide 15,120 and share many factors,
while random\_clock uses arbitrary integers. smooth\_random\_clock draws random periods that are also
divisors of 15,120 (5 to 120). If it matches prime\_clock, the structure is what matters, not the
reptend primes.

Same settings as experiment 2 (offset-max 108, 2000 steps), task periodic\_copy only, 8 seeds.
Every comparison uses length 256 and counts only if the gap is bigger than the larger of the two
spreads (std).

H8 (replication): prime\_clock again beats sin\_lin and sinusoidal at length 256.
Expectation: true, but with a smaller gap than before.

H9 (the key test): smooth\_random\_clock lands between random\_clock and prime\_clock, closer to
prime\_clock. If it ties prime\_clock, divisibility structure explains the effect. If it ties
random\_clock, the specific periods matter. Expectation: closer to prime\_clock.

H10: random\_clock is still the worst of the clock encodings. Expectation: true.

Run (about 30 minutes on CPU):
python pe\_experiment.py --task periodic\_copy --pe prime\_clock,smooth\_random\_clock,random\_clock,sin\_lin,sinusoidal --seeds 8 --steps 2000 --offset-max 108 --out results\_exp3.csv

