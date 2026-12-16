# HoloMotion V2 for G1 simulation

Choose `--backend holomotion_v2` to run the WholeBody-14 model_10000 controller at 50 Hz. The existing `holomotion` name still selects v1.4. The default controller stays unchanged. This integration supports benchmark evaluation and offline reference inference. It does not implement headset collection or hardware deployment.

| G1 profile | Simulator flag | Packaged URDF | Hand targets | Reference | Policy image |
|---|---|---|---|---|---|
| Dex3 with P1w wrist frames | `--robot G1FloatingBody` | [g1_dex3.urdf](../src/locomanilab/runtime/hmv2/g1_dex3.urdf) | 7 per hand | 50 × 79 | `ego_view` 320 × 240 |
| Revo2 with rot0 mount | `--robot G1Revo2` | [g1_revo2_rot0.urdf](../src/locomanilab/runtime/hmv2/g1_revo2_rot0.urdf) | 11 per hand | 50 × 87 | `ego_view_left` 640 × 360 |

## Setup

Use a fresh checkout and the benchmark simulation environment with MuJoCo 3.3.1, ONNX Runtime, PyYAML, NumPy, pyzmq, msgpack-numpy and video support. Install the [benchmark assets](hf_resources.md) for task scenes. EmptyEnv works without task downloads. Run these commands from the checkout in that environment.

```bash
git submodule update --init external/g1_backend external/humanoid_benchmark
export PYTHONPATH="$PWD/src:$PWD/external/g1_backend:$PWD/external/humanoid_benchmark:$PWD/external/humanoid_benchmark/robosuite_src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export BUNDLE=/path/to/authorized/model_10000_bundle
export OUTPUT=$(mktemp -d)
cp src/locomanilab/runtime/hmv2/policy.yaml "$OUTPUT/policy.yaml"
ln -s "$BUNDLE/model_10000.onnx" "$OUTPUT/model_10000.onnx"
ln -s "$BUNDLE/robot.urdf" "$OUTPUT/robot.urdf"
export POLICY="$OUTPUT/policy.yaml"
```

The [example manifest](../src/locomanilab/runtime/hmv2/policy.yaml) pins both SHA-256 digests. The worker verifies them before creating the ONNX session. Use the model bundle's own `robot.urdf` for the 14-link observation. Its link offsets are part of the learned input convention. Keep this file separate from the two full simulation robot descriptions. Weights and the model-specific FK file must be provisioned separately.

## Test both profiles

```bash
for ROBOT in G1FloatingBody G1Revo2; do
  python -m locomanilab.runtime.sim_client --backend holomotion_v2 \
    --policy-config "$POLICY" --robot "$ROBOT" --inference-backend onnx-cpu \
    --policy zero --env EmptyEnv --episodes 2 --max-steps 100 \
    --render video --video-dir "$OUTPUT/$ROBOT" --results-json "$OUTPUT/$ROBOT.json"
done
```

Each simulation process uses one robot. The zero policy holds the first measured pose. Inspect `results[].controller_steps`, `final_pelvis_height`, `errors` and `controller_sha256`. An EmptyEnv timeout is expected because the scene has no task gate. The pinned bridge reuses the G1 body mapping and the v1.4-named controller JSON. The V2 backend supplies the recurrent ONNX session, gains, targets and six-row window. It resets the KV cache, last action and heading alignment each episode. CPU is the default. Explicit `--inference-backend onnx-gpu` requires the CUDA provider.

## Use a policy server

Start a matching reference policy. Choose the robot explicitly. This example uses a Dex3 server.

```bash
python -m locomanilab.runtime.sim_client --backend holomotion_v2 \
  --policy-config "$POLICY" --robot G1FloatingBody --policy server \
  --host localhost --port 5550 --env IThorKitchenLiftEggplant --scene-id 13 \
  --fixed-scene --episodes 1 --max-steps 455 --render video \
  --video-dir "$OUTPUT/task" --results-json "$OUTPUT/task.json"
```

The client uses the benchmark ZMQ/msgpack-numpy protocol. Every 16 ticks it asks for a new 50-row chunk. Each tick consumes the current row and the next five rows, with no interpolation between chunks. At 50 Hz this gives 3.125 policy requests per simulated second. A mismatched hand width, invalid quaternion, missing reference or nonfinite value fails the episode.

* The request contains an RGB image in `video`, the task instruction, `state.joints` (body, left hand, right hand) and `state.base_pose` (physical pelvis xyz in metres and wxyz). State shapes are [1, 1, 43 or 51] and [1, 1, 7]. The wrist frames are available on the robot. The default policy receives only the head view.
* Reply with `reference` or `action.reference` as a two-dimensional float array. Each row contains body angles [0:29], body velocities [29:58], root xyz [58:61], root quaternion wxyz [61:65], then left and right hand angles. Use radians and the bridge's `G1_JOINT_NAMES` body order. The V2 network uses the reference poses and measured velocities. The velocity columns are retained for transport compatibility.
* Dex3 uses thumb 0–2, index 0–1, middle 0–1. Revo2 uses thumb metacarpal, proximal and distal, followed by proximal and distal for index, middle, ring and pinky. Hand targets go directly to the selected simulator's hand controller.

For offline inference replace `--policy server --host localhost --port 5550` with `--policy replay --reference-npy /path/to/reference.npy`. Save rows in the same column order with shape [T,79] or [T,87]. Set the step budget to the number of desired control ticks. Include five extra lookahead rows to reproduce the final window, otherwise the driver repeats the last row for lookahead. Replay starts at benchmark reset with fresh controller memory. Reproducing a particular demonstration also requires its spawn, object state and controller history.

## RoboOrchard and AIDI

The existing RoboOrchard server emits 87 columns for Revo2. Dex3 needs its own 79-column server or recorded references. No hand retargeting is performed. With the CLI environment and saved training job configured, inspect the plan first.

```bash
lab eval --model roboorchard --sim --backend holomotion_v2 --robot G1Revo2 \
  --run-dir /path/to/saved_job --policy-config "$POLICY" \
  --task IThorKitchenLiftEggplant_scene13 --video-dir "$OUTPUT/roboorchard" --dry-run
```

Remove `--dry-run` to run locally. For [offline AIDI packaging](aidi_roboorchard_eval.md) point `policy_config` to this manifest and `remote.models` to a worker directory containing both files under the same basenames. The loader selects V2 from the manifest. Package generation does not submit a job.

## Export both URDFs with their meshes

```bash
python -m locomanilab.runtime.hmv2.robots "$OUTPUT/robots"
```

The command copies the pinned mesh directories beside their URDFs. Use a new destination. The two descriptions are rooted at the pelvis and include joint limits, inertia, geometry, optical frames and Revo2 mimic relationships. At runtime the selected URDF joint set is checked against the pinned simulator actuators. MuJoCo continues to load the benchmark MJCF for contacts, constraints and actuation. The V2 client adds the two calibrated Dex3 P1w cameras in a temporary XML and reads the physical pelvis above the free-joint frame. The original robot files stay unchanged.

To regenerate the tracked descriptions in a development checkout, run `python scripts/robots/export_g1_urdfs.py ASSET_ROBOTS DEX3_LIMITS_URDF REVO2_LIMITS_URDF` with SciPy and MuJoCo. Use the pinned robosuite `models/assets/robots` folder and the corresponding SIMPLE `g1_29dof_with_dex3.urdf` and `g1_rot0_teleop_revo2.urdf` for velocity limits. See [third-party notices](../THIRD_PARTY.md).
