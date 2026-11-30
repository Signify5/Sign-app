# Browser and device testing

Date: 2026-11-29. Machine: Windows 10 (build 26300), one PC.

**Status of this page.** The matrix, scenario and figure results below come from an earlier browser run with an external Playwright runner. That runner is not in this repository and was not run again on 2026-11-29. The repository checks that were re-run in the final pass are listed under Commands, with their real output in `docs/pentest.md` section 7. Where this page says a result was re-run, it was run against the final code of that pass.

**These are emulations on Windows, not real devices.** No phone, tablet, Mac or iPhone was used. "iPhone" rows are the WebKit engine with an iPhone screen size and user agent. "Android" rows are Chromium with a Pixel-size or hand-written Galaxy-size profile. Real touch, real network, real GPUs, real speech recognition and the phone browsers' own chrome (address bar, keyboard overlay, safe areas) were not tested.

## Engines and what they are here

| Engine | Build used | What it stands for |
| --- | --- | --- |
| Chrome | Installed Chrome 158.0.8127.37, through Playwright `channel: 'chrome'` | Real Chrome, desktop. Also used for the Android rows |
| Edge | Installed Edge 158.0.4370.45, `channel: 'msedge'` | Real Edge, desktop |
| Firefox | Playwright's Firefox 159.0 build | Gecko engine. Not the retail Firefox channel. Firefox cannot emulate touch, so its phone rows are viewport-only |
| WebKit | Playwright's WebKit 27.2 build | The Safari engine, not Safari. Used as "Mobile Safari" with iPhone and iPad profiles. On Windows it reports a macOS user agent and has no speech recognition API |

Playwright 1.65.1 was used. The Firefox and WebKit builds were already installed; nothing else was downloaded.

## Matrix

Each row ran the full scenario list below. "Result" is checks passed of checks run, including the two slow-network checks on the Chromium rows that run them.

| Config | Engine | Viewport (CSS px) | Emulation | Result |
| --- | --- | --- | --- | --- |
| chrome-desktop-1440x900 | Chrome | 1440x900 | Desktop. Slow network runs here | 39/40 |
| edge-desktop-1440x900 | Edge | 1440x900 | Desktop | 35/36 |
| firefox-desktop-1440x900 | Firefox | 1440x900 | Desktop | 34/35 |
| webkit-desktop-1440x900 | WebKit | 1440x900 | Desktop | 34/35 |
| firefox-viewport-390x844 | Firefox | 390x844 | Viewport only, no touch | 34/35 |
| firefox-viewport-844x390 | Firefox | 844x390 | Viewport only, no touch | 34/35 |
| chrome-pixel7-412x915 | Chrome | 412x915 | Pixel 7 profile, touch. Slow network runs here | 39/40 |
| chrome-pixel7-915x412 | Chrome | 915x412 | Pixel 7 profile, landscape | 35/36 |
| chrome-galaxy-small-360x740 | Chrome | 360x740 | Hand-written Galaxy-size profile (not a Samsung device), touch, 3x | 35/36 |
| chrome-galaxy-small-740x360 | Chrome | 740x360 | Same profile, landscape | 35/36 |
| webkit-iphone-se-375x667 | WebKit | 375x667 | iPhone SE profile, touch | 34/35 |
| webkit-iphone-se-667x375 | WebKit | 667x375 | iPhone SE profile, landscape | 34/35 |
| webkit-iphone-14-390x844 | WebKit | 390x844 | iPhone 14 profile, touch | 34/35 |
| webkit-iphone-14-844x390 | WebKit | 844x390 | iPhone 14 profile, landscape | 34/35 |
| webkit-ipad-810x1080 | WebKit | 810x1080 | iPad (gen 7) profile, touch | 34/35 |
| webkit-ipad-1080x810 | WebKit | 1080x810 | iPad (gen 7) profile, landscape | 34/35 |

Total: 558 of 574 checks passed. All 16 failures are the same check: the skin-tone swatches are 28 px, below the 44 px target (see Open items).

## Scenarios

1. **Age check.** Shown on a first visit; the age field has focus; the app is locked behind it; no horizontal overflow.
2. **Under 13.** Age 12 is blocked, the app stays locked, `blocked` is stored, and the block is kept on reload.
3. **Pass and sign.** Age 20 passes and the app reaches ready. Typing `thank you` and pressing Enter fills the English and ASL lines. The 3D figure is drawn in a WebGL canvas, the timeline plays, the pose changes between timeline positions 2, 10 and 20, and the pass is kept on reload with no age question.
4. **Microphone.** Where a speech API exists (Chrome, Edge, and the Android rows), the button is enabled, and a click starts and stops it without disabling the text field. Where there is no speech API (Firefox, WebKit), the button is disabled and the page says why.
5. **Speed and style.** Arrow keys move the speed slider from 1.5x to 1.7x, and the value is kept on reload. The style button flips between cartoon and realistic and keeps the choice on reload. Close-up and Replay respond.
6. **Keyboard.** Tab reaches every control, and each stop shows a focus ring (`:focus-visible`).
7. **Privacy and terms.** Both open before any age answer, have the right heading, link to each other, link back to the app and to the contact address, and do not overflow.
8. **Storage blocked.** `localStorage` and `sessionStorage` throw `SecurityError`. The age check still shows, age 20 passes, a sentence signs, speed and style still work, and age 12 locks the app for that page load.
9. **Layout.** No horizontal overflow; no control clipped by the viewport; no overlapping controls; every control at least 44 by 44 px except the skin-tone swatches; the text field and mic are on the first screen.
10. **Slow network (Chromium only, CDP throttling).** Fast 3G (1.6 Mbit/s, 562 ms latency) reached ready in 9 to 10 s. Slow 3G (400 kbit/s, 2000 ms latency) reached ready in 34 to 35 s. Neither showed the error state, and a sentence signed after ready.

Every scenario also recorded page errors and console errors. None occurred on any row, except the Firefox warning below.

## Figure check

The screenshots were checked by eye (`signed.png`, `pose-*.png` per config), and by pixel counts:

- Desktop, every engine: the figure covers about 33% of the signer plate. The three timeline poses differ by a mean grey level of 5.0 and 4.4. Chrome, Edge, Firefox and WebKit gave the same numbers, so the drawing is the same in each engine.
- Portrait phones: 31 to 41% of the plate. Landscape phones: 15 to 20%, because the plate is shorter.

## Bugs found and fixed

1. **Short landscape phones: the text field was below the fold.** At 740x360 (a small Android held sideways) and at 667x375 (iPhone SE), the input's bottom edge was at 380 px, so the user had to scroll to reach it. The mic was on screen. The existing short-landscape rule shrank the plate, but it had only been tested at 844x390, so the 360 and 375 px high screens were never checked.
   - Fix in `gloss_to_asl/assets/hand/site_tpl.html`: a new media query for landscape phones up to 500 px high. It sets the signer plate to 170 px (it was taller before), and also tightens the brand padding, the controls' top padding and the gap above the text field. At 740x360 the input's bottom is now at 352 px (re-run in the final pass). The other sizes in the table above were measured in the earlier external run, not in the final pass.
   - Test: `tests/e2e/checks.js` `runShortLandscape`, run by `tests/e2e/run.js` at 740x360. `tests/test_web_build.py` checks the new rule string.
   - The CSP does not affect this rule: the page's inline style block is hashed at build time from the final text, and the built page contains no other `#view` height rule.

## Open items (not fixed)

- **Skin-tone swatches are 28 px, not 44 px.** They meet WCAG 2.2 AA (24 px). Five 44 px swatches would overlap the Replay button at 320 px width, which is why `tests/e2e/checks.js` exempts them. A larger hit area without a larger box would need a design decision.
- **Storage blocked means no memory of the age answer.** The gate shows again on every load, so a visitor under 13 can reload and answer again. This is in the code's comment and is a policy decision, not a bug.
- **Firefox warning at page load.** Firefox logs "The execution of microtasks on this page was reordered to avoid unsafe execution." with no source file (line 0). It is a warning only, with no visible effect. Chrome, Edge and WebKit do not log it.
- **"Speech input needs Chrome or Edge."** Shown where there is no speech API (Firefox here). A real Safari has `webkitSpeechRecognition`, so Safari users should not see it. Not verified on real Safari.
- **iPhone SE portrait crowding.** The view switch, Hands close-up and Style buttons sit close to the top of the signer's head, with a few pixels between them and slight overlap at the head's edge. Nothing is clipped or unreachable.
- **Tab order.** Keyboard focus reaches the 3D view controls (view mode, skin tones, close-up, style, Replay) before the mic and the text field. This follows the DOM order and was not changed.
- **Microphone permission in automation.** Chromium has no microphone permission in automation, so the mic click gives the "microphone is blocked" message. Real speech input was not tested.
- **Harness flake (not reproduced).** One early run of `node tests/e2e/run.js` exited with code 1 before printing any check results. It has not happened since: the final pass ran it five times (25 of 25 each time, on Windows and in the Linux container).

## Commands

- Build: `python -m gloss_to_asl.library --from-pack --web <dir> -o <dir>/library.html`
- Repo tests, final pass (Windows, Chrome 158): `python -m pytest tests -q` (169 passed, 1 skipped, 2 xfailed), `node tests/e2e/run.js` (25 of 25 passed; the browser checks also cover the short-landscape layout at 740x360 and the reports client).
- Chrome and Edge devices and sizes (existing harness, manual): `node tests/e2e/devices.js`. Not run in the final pass.

The matrix runner behind the table (Playwright, Firefox and WebKit) is not in the repository. It depends on a local Playwright install outside the repo, so it is kept out on purpose.
