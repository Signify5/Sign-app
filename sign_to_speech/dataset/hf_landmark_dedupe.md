# hf_asl near-duplicate landmark report

- hf_asl with features: 105929 / 105991
- val/test with features: 5724
- threshold: 0.010000 (cli)
- near-duplicates dropped: 216
- calib known-different NN median: 0.06669497489929199

Threshold defaults to the 1.0th percentile of nearest cosine distances between train clips of different glosses. An hf_asl clip whose nearest val/test distance is below that is marked near-duplicate (closer than almost all known-different train pairs).

Drop list: `sign_to_speech/dataset/hf_drop_list.json` (pass to `build_index.py --drop-list`).
