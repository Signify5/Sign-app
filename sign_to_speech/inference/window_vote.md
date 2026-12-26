# Window vote (JS port spec)

Inputs per hop: `probs[C]`, `handPresence` in [0,1], `motionEnergy` >= 0.
- windowLen=64, hop=8, fps=30.0
- require same top1 for K=2 consecutive windows
- mean confidence >= 0.55
- mean margin (top1-top2) >= 0.1
- cooldown=3 windows after an answer
- reject rest if handPresence < 0.3 or motionEnergy < 0.02
- abstain if vote split or thresholds fail
- added decision delay = (K-1)*hop/fps = 266.7 ms (budget < 500)

Read thresholds from `window_vote_thresholds.json` or abstain.json.window_vote.
