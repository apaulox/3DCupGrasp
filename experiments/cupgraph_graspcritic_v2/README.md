# CupGraph GraspCritic v2

Isolated improvement of handle candidate generation and final selection. Base recognition, HandleNet, common controller, fixed splits, and active root submission are preserved.
TRAIN only: candidate robot outcomes supervise a grasp-success critic. Internal calibration uses a deterministic holdout of TRAIN physical groups. VAL is not used for critic gradients. Inference uses public RGB-D, validity, K, camera_to_world and requested attributes only. No robot/annotation/scene-ID lookup or simulation at inference.

Exact physical scene/target signatures are used only to avoid duplicate TRAIN simulations. No such signature or data ID is a model feature.
