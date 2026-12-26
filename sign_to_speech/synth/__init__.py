"""Avatar-sourced synthetic landmark features for Sign -> Speech training.

Route (Section 4b): for each gloss shared by gloss_to_asl/assets/signs.json.gz
and the lexical manifest, load the pack's source MediaPipe motion NPZ from
clips/motion (the same tracks that retarget onto the 3D hand rig). Apply
randomized body proportions, camera yaw/pitch (3D world when present, else 2D
affine approx), speed, and noise, then emit sts_landmarks_v1 (64, 92) features.
No video is rendered. Avatar bone-quat FK projection was skipped: the motion
NPZs already are MediaPipe-like landmarks and avoid pack decode approximations.
"""
