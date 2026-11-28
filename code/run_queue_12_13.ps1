# Runs experiments 13 and 12 after experiment 11 has finished (waits for results_exp11.csv).
Set-Location C:\pe_test
$py = ".\venv\Scripts\python.exe"
while (-not (Test-Path results_exp11.csv)) { Start-Sleep -Seconds 60 }
& $py run_parallel.py --script pe_exp13.py --tasks mod_mul,mod_add --pes learned,value_clock,dlog10_clock,dlog6_clock,perm_clock --seeds 5 --workers 7 --threads 2 --out results_exp13_frac30.csv -- --steps 6000 --frac 0.3 *> runs_exp13_frac30.log
& $py run_parallel.py --script pe_exp13.py --tasks mod_mul,mod_add --pes learned,value_clock,dlog10_clock,dlog6_clock,perm_clock --seeds 5 --workers 7 --threads 2 --out results_exp13_frac10.csv -- --steps 6000 --frac 0.1 *> runs_exp13_frac10.log
& $py run_parallel.py --script pe_exp12.py --tasks periodic_copy,periodic_copy_coprime --pes rope,rope_res,rope_geo6,rope_geo6_int,rope_prime,rope_smooth,rope_randint --seeds 5 --workers 7 --threads 2 --out results_exp12.csv -- --steps 2000 *> runs_exp12.log
& $py run_parallel.py --script pe_exp12_text.py --tasks text --pes rope,rope_res,rope_geo6,rope_geo6_int,rope_prime,rope_smooth,rope_randint,nope --seeds 3 --workers 7 --threads 2 --out results_exp12_text.csv -- --steps 3000 *> runs_exp12_text.log
"queue finished" | Out-File runs_queue_done.txt
& $py run_parallel.py --script pe_exp12.py --tasks abs84_off,gated_copy_off --pes rope,rope_res,rope_geo6_int,rope_prime,rope_smooth,rope_randint --seeds 5 --workers 7 --threads 2 --out results_exp12b.csv -- --steps 2000 *> runs_exp12b.log
