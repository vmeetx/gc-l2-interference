# STOP B audit — d6ce286, one nvcc 12.6 -arch=sm_90 -cubin build, cuobjdump -sass (2026-11-06)
A1 PASS — k_residency_dep (10 CS2R) and k_concurrent_hops_dep (10): each closing CS2R SR_CLOCKLO is directly preceded by ISETP.NE on the LDG dest (e.g. LDG R11 → ISETP R11 → CS2R R16).
C1 PASS (pointer path) — SASS loads the stop flag as LDG.E.STRONG.SYS in both modes (volatile); under --stop-mem device stopB = g_stop_dev from cudaMalloc (pairs.cu:729-731). Go gate (startedB) stays host-mapped (pairs.cu:736).
C3 FAIL (literal) — k_stressor_na has 3 ATOMG: go-gate ADD (sass 3007) + MIN/MAX after the last loop backedge (3341-3343; kernels.cuh:296-297); none inside the loop. Hot k_stressor has MIN/MAX inside the loop (4009, 4061 before backedge 4065). Spec should say "no ATOM/RED in the chase loop".
D2 PASS — k_fma_loop loop body is 8× FFMA R5 only, no LDG/STG; R5 stored by STG.E after the loop (sass 296-338; kernels_new.cuh:230-231).
C4 PASS — twins set b.throttle = 0 (pairs.cu:628); k_stream receives b.throttle (pairs.cu:743/746); --twin-throttle accepts only 0 (pairs.cu:1780).
D1 PASS — chase_grid() = g.P.B.actual under --chase-grid b (pairs.cu:562), fatally asserted == dev_sms − split_a (pairs.cu:1864); both chase launches use it (pairs.cu:763,767).
E2 PASS — 6 *_dep sites: pairs.cu:501, 938, 943, 1427, 1713, 1714. No k_residency<<< or k_concurrent_hops<<< launches remain (grep, 0 hits).
F1 PASS — new-path allocs are lazy, in be_start (pairs.cu:729, 761) or setup_be (640-641), and every be_start precedes the timed hp_block / dep probe (pairs.cu:936, 1167, 1243, 1434). Memcpys are readbacks after be_stop (794-817). Ordering is from reading the code (INFERRED, no run).
Smoke assertions for STOP C: (1) device mode: stop latency < host mode, and B exits on g_stop_dev memset (pairs.cu:787); (2) atomics-off: ts_out min < max and rounds > 0; (3) chase grid in meta == B.actual; (4) twin rows throttle_cyc == 0; (5) fma hp out[] is not all zero and smid is recorded.
Next: amend the C3 wording in the prereg/§13 deviation log, or remove the end-of-kernel atomics.
