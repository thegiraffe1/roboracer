# Bicycle MPC investigation and offline lab

The ROS `map2_node` runs a MAP2-derived bicycle MPC, not a faithful implementation
of the complete MAP2 paper. It has five states (progress, lateral error, heading
error, speed, steering) and two inputs (acceleration and steering rate). It does
not include the paper's identified tire LUT or learned GP steering correction.
Vendor files remain unchanged. The design comparison and experimental findings
are in the generated investigation report.

## Velocity interface correction

The previous adapter published the next predicted speed, effectively measured
speed + acceleration × 0.05 s. Reinitializing from measured speed on every callback
made acceleration appear as a tiny velocity error in the downstream PI controller.
`SpeedCommand` now integrates optimized acceleration into a persistent target.
Tracking feedback bleeds target/measurement error (default 1/s), clips the rate to
the existing acceleration/deceleration bounds, and clips the target to [0, cap].
Each update integrates at most one period, so pauses cannot cause catch-up jumps.
Failure resets the target to zero; the normal repeated stop burst remains intact.
This is a velocity-interface approximation, not a calibrated torque/servo model.

The runtime also uses predicted steering directly, normalizes accepted nearly-unit
quaternions, rebases the progress warm-start, includes terminal actuator/corridor
constraints, and schedules nominal preview geometry using bounded acceleration.
Curvature is still frozen per shooting stage, not evaluated symbolically at each
optimized progress state. The corridor is a soft reference margin, not track or
vehicle-footprint collision geometry. No new simulator truth enters control. The solver's first return item retains a
legacy virtual-speed/yaw-rate proxy for compatibility and interface ablations;
the live node uses the optimized acceleration and predicted steering instead.
`v_x_min` is consequently a legacy proxy/validation setting, not an active bicycle
speed floor. The fixed-state solve output must not be reused as the speed target.

## Shared framework and controller adapter

The reusable infrastructure lives in `control.offline`; see
[OFFLINE_TESTING.md](OFFLINE_TESTING.md). It owns exclusive artifacts, source
snapshots, JSONL serialization and streaming replay selection. Other controllers
supply their own record payloads, execution/checkpoint callback and comparisons.
`map2_runtime.SolveTrace` adds bicycle solver provenance; `map2_offline` supplies
the bicycle plant, sweeps, rosbag extraction and exact acados replay adapter.
This separation leaves the shared infrastructure usable without acados or ROS.

## Environment and commands

From the sourced workspace root, use the isolated solver Python for solving:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
export ACADOS_SOURCE_DIR=/opt/acados
export LD_LIBRARY_PATH=/opt/acados/lib:$LD_LIBRARY_PATH
/opt/map2_venv/bin/python3 -m control.map2_offline --help
```

Every output directory is exclusive; choose a new name for each experiment.
Manifests contain the command, source snapshots/hashes, numerical versions,
acados revision and shared-library hashes. Seeds and plant assumptions are saved.
No offline command creates ROS nodes or publishes commands. Graph/simulator
connection is unnecessary. Synthetic results do not establish safe simulated laps.

```bash
# 43 nominal/tuning/plant-mismatch experiments, 12 s each except early exits:
/opt/map2_venv/bin/python3 -m control.map2_offline sweep \
  --output /tmp/mpc-sweep-NEW --steps 240 --seed 42

# An individual synthetic case, including the adapter PI/ramp mirror:
/opt/map2_venv/bin/python3 -m control.map2_offline experiment \
  --output /tmp/mpc-case-NEW --steps 240 --target 3 --curvature 0 \
  --plant '{"drive_mode":"adapter_pi","speed_noise":0.2,"spike_every":20}' \
  --set q_v=20 --set command_tracking_gain=1.0

# Pure solver replay of an exact newly recorded input/warm-start trace:
/opt/map2_venv/bin/python3 -m control.map2_offline replay \
  --trace /tmp/mpc-case-NEW/solves.jsonl --output /tmp/mpc-replay-NEW

# Reconstruct sensor cases from an existing finalized benchmark run:
python3 -m control.map2_offline extract --run benchmark_runs/runs/RUN_ID \
  --output /tmp/mpc-inputs-NEW --stride 10 --limit 60
/opt/map2_venv/bin/python3 -m control.map2_offline solve-cases \
  --dataset /tmp/mpc-inputs-NEW/cases.json --output /tmp/mpc-solves-NEW \
  --set 'nlp_solver_type="SQP"'
```

`map2_offline` is also installed as a control console script. Solves still require
an interpreter/environment with acados and CasADi. The extraction command imports
rosbag2 lazily and reads only localized pose, wheel odometry and requested drive.
It uses exact unique sensor-stamp pairs, validates geometry and records input-file
hashes. Last steering is a recording-order command proxy; old timer invocations,
callback consumption order, actuator state and warm starts are unavailable. These
cases support frozen-input sensitivity experiments, not exact historical control
replay or predictions of a counterfactual lap. Evaluation truth is never read by
extraction or solver replay.

## Live solve trace

`solve_trace_path` is an optional declared parameter, also accepted in a managed
benchmark component. Provide a new absolute filename in an existing writable
parent directory. It is opened exclusively, never overwrites a trace, and records
configuration, source/numerical provenance, solver inputs, primal/dual warm-start,
controls, states, solver statistics, source stamps and emitted commands. Traces
contain no evaluation truth. Logging adds work inside the control period; deadlines
include that overhead. Writer closure flushes buffered data, not per-record fsync.
Unexpected termination can leave a useful partial trace. Solver CPU timing excludes
Python parameter setup, getters, trace work and ROS transport.

Replay restores every recorded primal/dual iterate and input, then compares state
and control arrays with a declared tolerance. Reproducibility is conditional on
the recorded source and numerical environment; it is not a bit-exact portability
promise across compilers, architectures, library builds or hardware. Source mismatch
requires explicit `--allow-source-mismatch` and is labeled counterfactual. Numerical
version mismatch is rejected. Shared-library hashes are in the adjacent manifest
for offline runs; standalone live traces record versions/revision, not a complete
container image or opaque QP memory. The configured solver uses default cold QP
initialization; changing QP warm-start policy would require further state capture.

## Interpretation and limits

The synthetic plant is deliberately explicit: a lagged speed servo, or a
contract-tested mirror of the adapter PI/ramp branch followed by a generic motor
response. Neither plant is identified from AutoDRIVE. Delay, steering gain, clock
ratio, heading bias, noise and a lateral-acceleration cap are injected assumptions.
Plant state is used only as synthetic sensor/evaluation data. Default lateral cap
6.9 m/s² is a scenario parameter, not a measured friction bound. A corridor exit in
this model is not a simulator crash. Status 0 is not a plant-feasibility certificate.

Sweeps change one knob at a time at seed 42. The `dt` sweep changes both control
period and horizon duration; duration is held at 12 s, not the number of steps.
No claim of a global best tuning or general robustness follows from these cases.
Timing results under shared host load are measurements, not deadline guarantees.
Further useful advances need identified actuation delay/response, reliable sensor
time, a dynamic/friction-aware prediction, footprint/obstacle constraints and more
complete estimator/control timing evidence. Gain tuning alone cannot establish
those missing capabilities.

## Verification

```bash
ROS_DOMAIN_ID=68 python3 -m pytest \
  src/control/test/test_map2.py src/control/test/test_map2_node.py \
  src/control/test/test_map2_runtime.py src/control/test/test_map2_offline.py \
  src/control/test/test_map2_speed_loop.py \
  src/benchmark/test/test_config_artifacts.py src/benchmark/test/test_map2_settings.py -q
ACADOS_SOURCE_DIR=/opt/acados LD_LIBRARY_PATH=/opt/acados/lib:$LD_LIBRARY_PATH \
  /opt/map2_venv/bin/python3 -m pytest src/control/test/test_map2_bicycle.py -q
```

The speed-loop contract test calls the production adapter callback with synthetic
messages and compares every PI/ramp state against the offline mirror, including a
command gap and stopping. It does not create ROS participants. The real-solver
regression verifies control/state bounds and exact warm-start trace replay. Callback
regressions retain stale/invalid/nonfinite stops, late-solve rejection and stop bursts.

## Preserved investigation evidence

The [full investigation report](http://100.84.236.43:18766/7ffd71c9f1aa4bb0a62681ae9d091ce2/report.html)
contains the hypotheses, sensitivity results and plots. Its source corpus remains
under `ws/benchmark_runs/diagnostics/map2-offline-lab-20261204` and is deliberately
excluded from Git alongside sealed raw collections.

After the velocity-interface correction, Porto/MCL trials each completed one
warmup and two measured laps with zero recorded collisions:

| Speed cap (m/s) | Speed scale | Measured laps (s) | Run ID |
|---|---|---|---|
| 0.6 | 0.12 | 35.607, 35.616 | `map2-integrated-060-20261204T055706.079705Z` |
| 2.0 | 0.4 | 25.249, 25.694 | `map2-integrated-200-20261204T060329.798734Z` |
| 3.0 | 1.0 | 25.320, 25.878 | `map2-integrated-300-20261204T060821.292138Z` |

These are configured caps, not verified physical speeds. Wheel/native velocity
ratio was about 0.336 while encoder/world displacement agreed approximately;
the unresolved physics/transport time contract limits speed claims. Tracking
feedback and the adapter PI loop also limited achieved speed. Higher command caps
did not demonstrate faster physical laps. Tuning improved particular delayed toy
plants but did not remove model limits: unmodeled friction caused corridor exits
with solver status zero, and longer horizons exceeded the 50 ms deadline under
shared host load. Timing is not a deadline guarantee.

No truth-derived time factor was added to driving. The existing ground-truth
reset/relocalization dependencies described in `AGENTS.md` remain review debt;
this stack must not be described as fully ground-truth independent.
