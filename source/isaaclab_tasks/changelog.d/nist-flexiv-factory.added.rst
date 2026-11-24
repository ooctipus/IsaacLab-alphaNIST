* Registered ``IsaacContrib-Factory-Variant-Flexiv`` using the shared Factory variant MDP, GN01 grasp geometry and robot-specific action presets, with nominal training actuators separate from SRL replay.
* Corrected the packaged Flexiv arm's collision API placement so Newton imports its existing colliders.
* Convert collision-query search radii to authored mesh units so reset filtering rejects parts embedded in scaled gripper meshes.
* Preserve authored grasp heading for nearly upright pickup parts instead of deriving jaw yaw from numerical tilt noise.
* Check fingertip surfaces against the held part during variant reset acceptance, including fingers embedded inside wider parts.
