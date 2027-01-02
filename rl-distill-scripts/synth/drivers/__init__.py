"""Devbox-side launch drivers of the chess experiments: they turn plans (plans/) into supervised ScaleTrain pods.

  pack_ladder.py    an RL ladder (rl_scale_plan.band_plans) packed onto 4-GPU pods
  rnd_ladder.py     the rounded-law ladders (rl_scale_plan.rnd_plans), packed the same way, launched in passes under a GPU cap
  t5_ladder.py      the 500-token ladders (rl_scale_plan.t5_runs: the 10m to the 100m on B1-B3), one run per GPU, in passes under a GPU cap
  t5_double.py      a 500-token ladder's three largest batch sizes per size continued in place to twice their rollouts, in passes under a GPU cap
  t5_seeds.py       a 500-token ladder's smaller-rate runs repeated at other seeds (new puzzle order and sampling), to seed 0's budgets, in passes under a GPU cap
  a2_ladder.py      the approach-2 ladders (10m, 20m, 50m from three pretraining levels, fine-tuned and start-matched, three seeds), in passes under a GPU cap
  a2_opd.py         the approach-2 comparison's distillations: per compute budget the teacher checkpoint that fits, from every seed, in passes under a GPU cap
  split_pods.py     queued multi-GPU pod plans relaunched as one-GPU pods, each on both capacity pools
  ev_sweep.py       the even-validation sweep's driver: pods, seed-1 picks and continuations, one pass per call
  opd_waves.py      on-policy distillation in waves while the teachers' RL ladder trains, and the B3 ablations
  rnd_opd.py        reverse-KL distillation of the rounded-law ladders' teachers in 500-step stages, in passes under the GPU cap
  pick_teachers.py  the teacher rule: which checkpoints of an RL ladder are distilled
  racer.py          cancels the copy that starts second when a pod is queued on both capacity pools
  pods.py           a supervised pod: launch (launch_synth_st.sh), supervisor state, cancel
  paths.py          this checkout's synth dir, the S3 root, the main checkout, the supervisors' state root
  fkl_local.py      the forward-KL start-point control on the devbox's GPUs: its commands, stage by stage

pack_ladder, rnd_ladder, t5_ladder, t5_double, t5_seeds, a2_ladder, a2_opd, rnd_opd, split_pods, ev_sweep, opd_waves and racer submit and cancel real jobs, and only with --launch: without it
each prints what it would do and writes nothing (but the local mirror: opd_waves --sync, rnd_opd without --no-sync). A tag whose supervisor is up is not launched again (pods.launch): the
launcher would replace it while its job runs on. fkl_local prints its commands and runs them only with --run. Each of
the seven takes --state-dir (its ledgers and plans; never a default next to the script, so a copy of a script cannot miss
or pick up a ledger); the six that launch pods (all but racer) also take --code-ref (the commit the pods run;
ledgers/README.md lists what each experiment ran on). Importing a module does nothing; tests/test_drivers_rl.py and
tests/test_drivers_opd.py run them against fakes. Where they differ from the figs/ scripts that made the published
launches: README.md, section Drivers.
"""
