# Resumes experiments 12, 12-text, 12b, 11b after the memory-pressure stop on 2026-11-28 (5 workers instead of 7).
# run_parallel.py skips jobs whose per-job CSV already exists, so finished runs are not repeated.
Set-Location C:\pe_test
$py = ".\venv\Scripts\python.exe"
$w = "--workers", "5", "--threads", "2"
& $py run_parallel.py --script pe_exp12.py --tasks periodic_copy,periodic_copy_coprime --pes rope,rope_res,rope_geo6,rope_geo6_int,rope_prime,rope_smooth,rope_randint --seeds 5 @w --out results_exp12.csv -- --steps 2000 *> runs_exp12.log
& $py run_parallel.py --script pe_exp12_text.py --tasks text --pes rope,rope_res,rope_geo6,rope_geo6_int,rope_prime,rope_smooth,rope_randint,nope --seeds 3 @w --out results_exp12_text.csv -- --steps 3000 *> runs_exp12_text.log
& $py run_parallel.py --script pe_exp12.py --tasks abs84_off,gated_copy_off --pes rope,rope_res,rope_geo6_int,rope_prime,rope_smooth,rope_randint --seeds 5 @w --out results_exp12b.csv -- --steps 2000 *> runs_exp12b.log
& $py run_parallel.py --script pe_exp11b.py --tasks gated_c20,gated_c22 --pes alibi,sinlin_alibi,clock_alibi,randclock_alibi,smoothclock_alibi,clock_lap --seeds 5 @w --out results_exp11b.csv -- --steps 2000 --offset-max 108 *> runs_exp11b.log
& $py run_parallel.py --script pe_exp11b.py --tasks gated_copy_off --pes randclock_alibi,smoothclock_alibi --seeds 5 @w --out results_exp11b_c28.csv -- --steps 2000 --offset-max 108 *> runs_exp11b_c28.log
"resume queue finished" | Out-File runs_queue_done.txt
