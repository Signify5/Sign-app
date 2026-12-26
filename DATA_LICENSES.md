# Data licences (Sign-to-Speech sources)

ASCII only. Be factual. Where rights are ambiguous this file says UNCLEAR
instead of guessing. This is not legal advice.

Inference for M1 stays on-device in the browser. No cloud calls at runtime.
Never commit raw video. Model weights may be committed only when licence
analysis for that training mix allows it.

For each source: licence name, what we may do, what we must not do, attribution.

---

## 1. WLASL (in use)

- Licence name: Computational Use of Data Agreement (C-UDA) 1.0
- URLs: https://github.com/dxli94/WLASL ; https://cdla.dev/computational-use-of-data-agreement-v1-0/ ; local copies referenced from the WLASL repo (`C-UDA-1.0.pdf`)
- May: use/modify/distribute Data for Computational Use under C-UDA; train models; C-UDA section 2.2 does not restrict Results (including AI models that do not include more than a de minimis portion of the Data)
- Must not: use Data outside Computational Use; redistribute Data without attribution and without binding recipients to C-UDA; treat third-party YouTube/source-site terms as waived (WLASL aggregates third-party URLs)
- Commercial product use: authors also state academic / no commercial usage for WLASL data. C-UDA Results are unrestricted by C-UDA itself, but project NOTICE currently treats the overall pack as non-commercial. UNCLEAR whether a commercial Sign-to-Speech product shipping only weights is safe without counsel.
- Attribution: Li, Rodriguez, Yu, Li. "Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison", WACV 2020. https://github.com/dxli94/WLASL
- Consent note: research.md records that WLASL is scraped with no documented signer consent.

## 2. ASL Signbank (in use)

- Licence name: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0), plus site conditions
- URL: https://aslsignbank.com/about/conditions/
- May: reuse/share images and videos with citation for non-commercial work; site separately allows limited commercial publication use when properly cited and material is a small fraction of the work (about 5-10%); contact them if unsure
- Must not: use draft (non-teal) media in disseminated work; ignore attribution; assume blanket commercial ML training rights (default CC is NC + SA)
- Ship weights: NC and ShareAlike make commercial shipping of models trained on Signbank video UNCLEAR / likely restricted without permission
- Attribution example: (ASL Signbank, 2026). Hochgesang, J. A., Crasborn, O., & Lillo-Martin, D. ASL Signbank. https://aslsignbank.com . https://doi.org/10.6084/m9.figshare.9741788

## 3. Hugging Face akasheroor / Aslense (`hf_asl`, in use)

- Licence name on card: MIT License
- URL: https://huggingface.co/datasets/akasheroor/American-Sign-Language-Dataset
- Provenance warning: card states videos were scraped from multiple sources. Local dedupe found exact byte duplicates of WLASL (and checks against Signbank). MIT on the HF card does **not** replace upstream WLASL C-UDA or other source terms for those bytes.
- May: train for research using non-overlapping clips after dedupe; follow MIT for material that is truly original to that release (UNCLEAR which files those are)
- Must not: treat the whole set as MIT-cleared for commercial redistribution; ship or rehost scraped WLASL copies; ignore `hf_asl` dedupe drop lists
- Ship weights: UNCLEAR if training mix included WLASL-duplicate or other uncleared scrapes
- Attribution: per HF card (Zahid Yasin Mittha / akasheroor, 2025) plus upstream attributions for any overlapping sources

## 4. ASL Citizen (experiment only; never ship)

- Licence name: Microsoft Research License Terms (dataset page)
- URL: https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/
- Size / access: ~42.8 GB; https://www.microsoft.com/en-us/download/details.aspx?id=105253 ; wget URL published on project page
- May: use/modify data solely for non-commercial, non-revenue-generating research; publish papers that do not include a material/substantial portion of the Materials; contact ASL_Citizen@microsoft.com for commercial interest
- Must not: distribute the data or modifications; share/publish/lend Materials; use personal data beyond consented research purpose; contact signers; retain personal data after research ends (destroy requirement); ship this data in the product
- Ship weights: UNCLEAR under MSR terms (object code distribution forbidden when object code is included; data distribution forbidden). Project rule: experiment only, never shipped.
- Baseline code repo is separate MIT; that does not re-license the dataset.
- Attribution: cite the ASL Citizen paper from the project page; credit Microsoft Research and listed collaborators.

## 5. MS-ASL (annotations downloaded under `datasets/extra/ms_asl/`)

- Licence name: Computational Use of Data Agreement (C-UDA) (release README cites C-UDA; PDF `C-UDA-0.1_annotated_discussion.pdf` in the zip)
- URLs: https://www.microsoft.com/en-us/research/project/ms-asl/ ; https://www.microsoft.com/en-us/download/details.aspx?id=100121
- May: computational use of annotations under C-UDA; train models; Results unrestricted by C-UDA as defined there
- Must not: ignore C-UDA redistribution rules for Data; ignore YouTube Terms when fetching source videos; assume all URLs still resolve
- Ship weights: same pattern as WLASL (C-UDA Results OK; overall product commercial posture UNCLEAR / follow NOTICE)
- Attribution: Vaezi Joze, Koller. "MS-ASL: A Large-Scale Data Set and Benchmark for Understanding American Sign Language", BMVC 2019.

## 6. Kaggle Google Isolated Sign Language Recognition (ASL Signs; downloaded by the owner as a zip, to be placed under `datasets/extra/kaggle_asl_signs/`)

- Licence name: CC BY 4.0 (competition acknowledgements)
- URL: https://www.kaggle.com/competitions/asl-signs/overview/acknowledgements
- May: use landmarks with attribution; commercial use allowed by CC BY
- Must not: re-identify signers; ignore data-card intent notes (educational-game focus; not presented as ASL-to-English translation corpus)
- Ship weights: allowed under CC BY with attribution (still respect privacy notes)
- Gate: Kaggle account / competition rules acceptance required to download (~40 GB+ archive); the owner accepted the rules and downloaded it
- Contents: MediaPipe Holistic landmark sequences (parquet) for 250 signs, 21 signers, phone-camera capture; no RGB video
- Use here: training data only (train split; held-out evaluation stays on WLASL signers)
- Attribution (CC BY 4.0): "Google - Isolated Sign Language Recognition", Kaggle competition data (https://www.kaggle.com/competitions/asl-signs), collected with the Deaf community via the PopSign project; licensed CC BY 4.0. Credit this in any published site or paper.

## 6b. PopSign ASL v1.0 (isolated-sign game videos; landmarks only kept; in use)

- Licence name: CC BY 4.0
- URL: https://signdata.cc.gatech.edu/view/ (data hosted at signdata.cc.gatech.edu/data/popsign_v1_0/)
- May: use, adapt and redistribute, including commercially, with attribution
- Must not: remove attribution; imply endorsement; re-identify signers
- Ship weights: allowed with attribution
- Contents: smartphone-recorded isolated-sign videos from Deaf and hard-of-hearing signers (250 signs; 105 overlap this project's 741-word list)
- Use here: videos downloaded one sign at a time, MediaPipe landmarks extracted (64 x 92 features), video deleted immediately; only landmark features are kept. Train split capped at 100 clips per sign (spread across signers); earlier val/test-split clips are used as extra training data only. Checked for near-duplicates against the hold-out val/test clips and Kaggle ASL Signs: none found (sign_to_speech/dataset/common741/popsign_dedupe_report.json).
- Note: the download host's TLS certificate does not validate on the build machine; the owner approved fetching it with certificate checking off for this one host.
- Attribution (CC BY 4.0): Starner, T., Forbes, S., So, M., Martin, D., Sridhar, R., Deshpande, G., Sepah, S., Shahryar, S., Bhardwaj, K., Kwok, T., Sehgal, D., Hilliard, S., Squire, B., Ross, N., Mithal, M., Kumar, M., Hamilton, H., Deruyter, R., Chollampatt, S., Chaudhry, K., Barnett, B., Harris, A., Calamaro, N., Moghadam, M., Vrabel, R., Shahriar, T., Ratcliff, T. "PopSign ASL v1.0: An Isolated American Sign Language Dataset Collected via Smartphones", NeurIPS 2023 Datasets and Benchmarks Track.

## 6c. PopSign ASL v2.1 (`popsign21`, 95 words v1.0 did not give; landmarks only used; in use)

- Licence name: CC BY 4.0
- URL: https://signdata.cc.gatech.edu/ (data under /data/popsign_v2_1/game/)
- May / must not / ship weights: as for PopSign v1.0 above
- Use here: all of its train, val and test splits are training data only; frames are decoded and shrunk to 1280 px, landmarks extracted, video deleted
- Attribution: as for PopSign v1.0 above

## 6d. Internet Archive `asl-dictionary` collection (`ia_asl`, in use)

- Licence name: each item used is marked "Public Domain" in its metadata (uploader-stated; not independently verified)
- URL: https://archive.org/details/asl-dictionary
- May: use for training, as far as the public-domain marking is right
- Must not: re-identify signers
- Ship weights: UNCLEAR until the marking is confirmed
- Use here: training data only

## 7. ASL-LEX 2.0 (CSV downloaded under `datasets/extra/asl_lex/`)

- Licence name: Creative Commons Attribution 4.0 International (CC BY 4.0) for the database and visualization **excluding sign reference videos**
- URLs: https://asl-lex.org/download.html ; https://osf.io/zpha4/
- Note: ASL-LEX GitHub README historically said CC BY-NC; prefer the current asl-lex.org download page statement for the DB
- May: reuse/remix DB fields with credit; analyse gloss overlap / frequency
- Must not: assume reference videos are CC BY (explicitly excluded); scrape site videos for training under the DB licence
- Ship weights: N/A for CSV-only use
- Attribution: cite Sevcikova Sehyr et al. 2021 (ASL-LEX 2.0) and Caselli et al. 2017 (ASL-LEX 1.0) as required on the download page

## 8. OpenASL (TSV downloaded under `datasets/extra/openasl/`)

- Licence name: Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)
- URL: https://github.com/chevalierNoir/OpenASL/blob/main/LICENSE.md
- May: share the Licensed Material for NonCommercial purposes; produce Adapted Material for NonCommercial purposes but not Share it (ND)
- Must not: commercial use; share adapted material
- Ship weights: UNCLEAR / likely restricted (ND + NC)
- Videos: downloaded separately from YouTube under YouTube ToS (not part of this TSV drop)
- Attribution: per OpenASL README / paper "Open-Domain Sign Language Translation Learned from Online Video"

## 9. YouTube-ASL (video ID list under `datasets/extra/youtube_asl/`)

- Licence name: UNCLEAR for a single named dataset licence on the README; datasheet discusses YouTube ToS for videos; ID list obtained from public GCS prefix `gresearch/youtube-asl`
- URLs: https://github.com/google-research/google-research/tree/master/youtube_asl ; https://arxiv.org/abs/2306.15162
- May: use the published ID list as a pointer set for research exploration
- Must not: rehost YouTube videos as if they were openly licensed; ignore YouTube ToS and uploader rights
- Ship weights: UNCLEAR
- Attribution: Uthus, Tanzer, Georg. YouTube-ASL (arXiv:2306.15162)

## 10. How2Sign (considered; not downloaded)

- Licence name: homepage states "publicly available for research purposes only"; third-party summaries often say CC BY-NC 4.0 - treat named CC claim as UNCLEAR without a licence file on the homepage drop
- URL: https://how2sign.github.io/
- May: research use as stated
- Must not: commercial use; redistribute How2 source material the authors say they cannot redistribute
- Ship weights: UNCLEAR / research-only posture
- Attribution: Duarte et al., How2Sign, CVPR 2021

## 11. ASLLRP Sign Bank / ASLLVD (considered; local metadata may exist elsewhere)

- Licence name: project-specific terms (research and education only)
- URLs: https://www.bu.edu/asllrp/SignStream/3/signbank-lic.html ; https://www.bu.edu/asllrp/dai-terms.html
- May: research/education use after agreeing to terms
- Must not: redistribute without permission; commercial use without explicit permission; patents/copyrights based on the material
- Ship weights: UNCLEAR / likely restricted for commercial product
- Gate: account / form acceptance

## 12. Purdue RVL-SLLL (considered; not downloaded)

- Licence name: signed database agreement (research only)
- URL: https://engineering.purdue.edu/RVL/Database/ASL/Agreement.pdf
- May: research in the named department/group after signing
- Must not: copy/distribute; put on a website; commercial/profit use
- Ship weights: UNCLEAR / agreement forbids commercial product use of the database
- Gate: signed agreement + credentials

## 13. ChicagoFSWild / ChicagoFSWild+ (considered; not downloaded)

- Licence name: UNCLEAR (no named licence on the project page)
- URL: https://home.ttic.edu/~klivescu/ChicagoFSWild.htm
- Page states public release for research/accessibility/linguistic/CV purposes
- May / must not / ship weights: UNCLEAR until a named licence or written permission exists
- Gate: direct tgz links (14 GB / 82 GB); confirm licence before use

## 14. ASLG-PC12 (considered; text only)

- Licence name: CC BY-NC 4.0
- URL: https://www.sign-lang.uni-hamburg.de/lrec/data/aslgpc12.html
- May: non-commercial text research with attribution
- Must not: commercial use; expect video (there is none)
- Not useful for Model B ISLR training

## 15. Sign Language MNIST and similar static-letter image sets

- Also in this group: Kaggle `ayuraj/asl-dataset` (2,515 still JPEGs, letters and digits; in `datasets/Kaggle ASL Dataset/`). Licence: CC0 1.0 Public Domain Dedication (per the owner, from the Kaggle dataset page; verify the page text if you publish). May: use, modify and redistribute without conditions; no attribution required (still polite to credit). Not used in training; at most relevant to the fingerspell decoder (static images, not motion).

- Not useful for Model B lexical sequence recognition
- Do not spend download budget here

## 16. Handspeak / Lifeprint (ASL University) / SpreadTheSign (considered; do not download)

- Handspeak: copyright page forbids scrape/download for AI/ML training (https://www.handspeak.com/info/index.php?info=copyright)
- Lifeprint / ASLU: permission page forbids use in apps/online tools (https://www.lifeprint.com/asl101/pages-layout/permission.htm)
- SpreadTheSign: not allowed to download/use videos/data without permission (https://www.spreadthesign.com/en.us/about/)
- May: nothing for training without an explicit licence from the rightsholder
- Must not: scrape, mirror, or train

## 17. Website dictionaries generally (Handspeak, Lifeprint, SpreadTheSign, ASLU, etc.)

Treated as all-rights-reserved / ToS-restricted media. Not a substitute for a research dataset licence.

---

## Shipping cheatsheet (factual, short)

| Source | Train locally (research) | Ship raw data | Ship model weights |
| --- | --- | --- | --- |
| WLASL | Yes under C-UDA Computational Use | No (keep out of git; C-UDA rules if redistributing) | Results OK under C-UDA; commercial product posture UNCLEAR / NOTICE says non-commercial |
| Signbank | Yes for NC research with attribution | No in git; CC BY-NC-SA limits | NC/SA -> UNCLEAR for commercial ship |
| hf_asl | Research after dedupe; upstream terms still attach | No | UNCLEAR |
| ASL Citizen | Yes if you accept MSR research terms | No | Experiment only; do not ship |
| MS-ASL | Yes under C-UDA | Annotations ok under C-UDA rules; videos are YT | Results OK under C-UDA; commercial UNCLEAR |
| Kaggle GISLR | Yes under CC BY | Follow CC BY | Yes with attribution |
| PopSign v1.0 | Yes under CC BY | Follow CC BY (landmarks only kept here) | Yes with attribution |
| OpenASL | NC research; ND limits sharing adaptations | TSV NC share ok; videos YT | UNCLEAR |
| How2Sign / ASLLRP / Purdue | Research only as stated | No | UNCLEAR / no |
| Handspeak / Lifeprint / SpreadTheSign | No | No | No |
