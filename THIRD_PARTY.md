# Third-party source notices

The main LocoManiLab package is MIT-licensed. Dependencies, robot assets, weights,
and datasets retain their own terms; the root license does not relicense them.

`scripts/aidi/submit_locomanilab_eval.py` was developed as a RoboOrchard submit
entry point and is retained here for reproducible internal delivery. Its Apache
2.0 license and copyright notice are preserved in the file.

The HoloMotion runtime and SIMPLE transport glue are documented in
`external/g1_backend/THIRD_PARTY_NOTICES.md` and
`external/g1_backend/g1_bridge/holomotion_v14/SOURCE.md`.
The Revo2 robot description, meshes and calibration are documented in
`external/humanoid_benchmark/robosuite_src/robosuite/models/assets/robots/g1_revo2/SOURCE.md`.
Both dependencies preserve source revisions and hashes. Their inclusion in an
internal dependency branch does not grant additional redistribution rights.
No model weights or downloaded task asset archives are included in this change.

The HoloMotion V2 controller port in `src/locomanilab/runtime/hmv2` uses the
internal HoloMotion V2 WholeBody-14 inference convention. Its robot URDFs
derive from the pinned humanoid_benchmark G1 and G1 Revo2 MJCFs and SIMPLE
velocity limits. The Dex3 wrist transforms follow the P1w calibration.
Robot descriptions and referenced assets retain their upstream terms.
The export command copies meshes from the initialized dependency locally.
The model_10000 weights and its FK description are separate inputs.
