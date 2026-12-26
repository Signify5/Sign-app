# Prune candidates (common-300)

Proposed removals only. Does not rewrite the active word list. Review then pass prune_exclude.txt via --exclude-file on a rebuild.

Evidence runs: sign_to_speech\train\runs\bakeoff\06_gru_large_vel_geo, sign_to_speech\train\runs\bakeoff\08_best_arch_phon, sign_to_speech\train\runs\bakeoff\05_transformer_vel_geo, sign_to_speech\train\runs\bakeoff\04_tcn_vel_geo

| gloss | heldout_acc | signers | reasons |
| --- | ---: | ---: | --- |
| almost | 0.000 | 3 | low_heldout_acc=0.000 |
| keep | 0.000 | 4 | initialized_loan, low_heldout_acc=0.000 |
| person | 0.000 | 4 | initialized_loan, low_heldout_acc=0.000 |
| former | 0.000 | 4 | function_or_ambiguous_gloss, low_heldout_acc=0.000 |
| long | 0.000 | 5 | low_heldout_acc=0.000 |
| contact | 0.000 | 6 | low_heldout_acc=0.000 |
| chair | 0.000 | 7 | low_heldout_acc=0.000 |
| favorite | 0.000 | 10 | low_heldout_acc=0.000 |
| give | 0.000 | 12 | low_heldout_acc=0.000 |
| funny | 0.000 | 13 | low_heldout_acc=0.000 |
| now | 0.000 | 18 | low_heldout_acc=0.000 |
| drink | 0.000 | 24 | low_heldout_acc=0.000 |
| friend | 0.056 | 26 | low_heldout_acc=0.056 |
| make | 0.083 | 5 | low_heldout_acc=0.083 |
| business | 0.125 | 11 | initialized_loan, low_heldout_acc=0.125 |
| special | 0.143 | 6 | low_heldout_acc=0.143 |
| mad | 0.143 | 14 | low_heldout_acc=0.143 |
| winter | 0.167 | 10 | low_heldout_acc=0.167 |
| cook | 0.167 | 16 | low_heldout_acc=0.167 |
| think | 0.188 | 11 | low_heldout_acc=0.188 |
| happy | 0.188 | 18 | low_heldout_acc=0.188 |
| taste | 0.200 | 4 | low_heldout_acc=0.200 |
| average | 0.200 | 4 | function_or_ambiguous_gloss, low_heldout_acc=0.200 |
| find | 0.200 | 10 | initialized_loan, low_heldout_acc=0.200 |
| technology | 0.250 | 3 | function_or_ambiguous_gloss |
| really | 0.333 | 3 | function_or_ambiguous_gloss |
| half | 0.429 | 7 | initialized_loan, fingerspelled_loan |
| once | 0.500 | 3 | initialized_loan |
| law | 0.625 | 8 | initialized_loan |
| group | 0.688 | 9 | initialized_loan |
| green | 0.714 | 24 | initialized_loan |
| language | 0.750 | 11 | initialized_loan |
| six | 0.750 | 11 | initialized_loan |
| movie | 0.771 | 14 | multiple_asllex_signs_for_lemma |
| normal | 0.857 | 3 | initialized_loan |
| later | 0.875 | 14 | initialized_loan |
| one | 0.938 | 15 | initialized_loan |
| night | 0.975 | 19 | multiple_asllex_signs_for_lemma |
| place | 1.000 | 3 | initialized_loan |
| category | 1.000 | 3 | function_or_ambiguous_gloss, initialized_loan |
| off | 1.000 | 4 | initialized_loan, fingerspelled_loan |
| cannot | - | 4 | function_or_ambiguous_gloss |
| culture | 1.000 | 4 | initialized_loan |
| reason | 1.000 | 4 | initialized_loan |
| respect | 1.000 | 4 | initialized_loan |
| program | 1.000 | 4 | initialized_loan |
| energy | - | 5 | initialized_loan |
| still | 1.000 | 6 | function_or_ambiguous_gloss |
| idea | - | 6 | initialized_loan |
| use | 1.000 | 8 | initialized_loan |
| date | - | 8 | initialized_loan |
| team | 1.000 | 9 | initialized_loan |
| world | 1.000 | 9 | initialized_loan |
| since | 1.000 | 10 | function_or_ambiguous_gloss |
| busy | 1.000 | 11 | initialized_loan |
| seven | 1.000 | 12 | initialized_loan |
| people | 1.000 | 13 | initialized_loan |
| breakfast | - | 13 | initialized_loan |
| office | 1.000 | 14 | initialized_loan |
| kitchen | - | 14 | initialized_loan |
| ready | 1.000 | 15 | initialized_loan |
| restaurant | 1.000 | 15 | initialized_loan |
| university | 1.000 | 16 | initialized_loan |
| shoes | 1.000 | 17 | initialized_loan |
| bathroom | 1.000 | 19 | multiple_asllex_signs_for_lemma |
| name | 1.000 | 22 | initialized_loan |
| family | 1.000 | 27 | initialized_loan |
| water | 1.000 | 28 | initialized_loan |

## Suggested replacements (from common_glosses_ranked.json)

- food
- he
- alright
- toilet
- what for
- videophone
- hungry
- accident
- chocolate
- tease
- window
- champ
- egg
- text
- erase
- noon
- promise
- onion
- imagine
- awake
- state
- tendency
- boss
- smart
- continue
- park
- compete
- bird
- socks
- clueless
- vlog
- stupid
- confused
- analyze
- feed
- motivation
- few
- appointment
- opinion
- husband

