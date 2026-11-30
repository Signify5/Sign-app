# Legal scope: Signify website (research note)

Date of research: 2026-11-29.

NOT LEGAL ADVICE. This is a research note written by an AI tool from official
sources it could reach from this environment. It is not reviewed by a lawyer,
it does not cover every jurisdiction, and it may be out of date. Before launch
or any change in data handling, a qualified lawyer in each relevant
jurisdiction should review it.

## 1. Scenario assumed

- Free, non-commercial public website run by a US-based student team.
- Reachable worldwide. No accounts, no sign-in, no payments.
- Input: typed text and microphone speech (browser speech recognition).
- Intended rule: under-13s are blocked. The code now does this on the website
  (2026-11-29): before the app opens, the page asks the visitor's age. Under 13
  is blocked and the block is remembered in the browser. The age is typed by the
  visitor and is not checked, so this is a self-declared limit, not age
  verification. The age itself is not stored or sent. The desktop app has no
  age check.
- First-party error and usage reports (optional): the website sends them only
  when it is built with a collector address (`TELEMETRY_URL`), and only after the
  visitor passes the age check. Whether the production build has that address
  set is a repository setting that this note did not check. The collector runs
  on Cloudflare Workers with a D1 database, and keeps reports for 30 days. The
  collector does not store IP addresses, but Cloudflare receives each request.

## 2. Facts from the code and pages (what the site does today)

- No server-side code on the site; it is static files on GitHub Pages.
- Typed and spoken text stay in the browser and are shown locally. The page
  stores two preferences in localStorage: `signify.speed` and `signify-style`.
- Speech input uses the browser's Web Speech API. The Web Speech spec says
  that when `processLocally` is false (the default), "user speech data might be
  sent to a remote server for processing" (W3C draft, Privacy section). Which
  company receives that audio depends on the user's browser; the site cannot
  control it.
- The page loads three.js from jsDelivr and fonts from Google Fonts. Those
  requests are made by the visitor's browser to third parties (see
  `pentest.md`, egress check).
- GitHub Pages logs visitor IP addresses. GitHub states: "When a GitHub Pages
  site is visited, the visitor's IP address is logged and stored for security
  purposes, regardless of whether the visitor has signed into GitHub or not."
  (https://docs.github.com/en/pages/getting-started-with-github-pages/about-github-pages)
- The desktop Python app (not the website) can record microphone audio to a
  local `recordings/` folder. Since 2026-11-29 this is opt-in: the box is off by
  default and the user must tick it before pressing Start. The README and the
  privacy page describe it. The app's build sends no reports to the collector.
  No network capture was made to confirm that the app sends nothing else.

## 3. United States

### 3.1 COPPA (15 U.S.C. 6501 et seq.; 16 CFR Part 312)

Source: eCFR, 16 CFR Part 312 (https://www.ecfr.gov/current/title-16/chapter-I/subchapter-C/part-312).
Amendments: 90 FR 16918, published 2025-04-22, effective 2025-06-23, with
compliance by 2026-04-22 (https://www.federalregister.gov/documents/2025/04/22/2025-05904/childrens-online-privacy-protection-rule).

Points that matter for this scenario (from the current text):

- Personal information (16 CFR 312.2) includes: a persistent identifier that
  recognizes a user over time and across sites, which the rule says includes "an
  Internet Protocol (IP) address" and a cookie customer number; an audio file
  that contains a child's voice; and a biometric identifier, which includes
  "voiceprints". So IP addresses in server or analytics logs, and any voice
  recording, can count as personal information.
- "Website or online service directed to children" is decided by subject
  matter, visual content, characters, music and language, among other factors
  (16 CFR 312.2). A site for learning sign language may attract children. The
  team should document the decision that it is not directed to children.
- A general-audience site does not have to investigate visitor ages, but
  "operators will be held to have acquired actual knowledge" when they learn a
  user is a child (FTC COPPA FAQ H.1; copy of the FTC FAQ read at
  https://ago.vermont.gov/sites/ago/files/wp-content/uploads/2018/02/FTC-Complying-with-COPPA_-Frequently-Asked-Questions.pdf;
  the FTC's own page returned HTTP 404 when fetched, so the copy is cited).
- Blocking under-13s is allowed on a general-audience site (FTC COPPA FAQ H.3
  in the same copy). The age screen must be neutral: ask for age in a way that
  does not encourage children to lie, and prevent going back to change it. The
  copy is dated (2018 Vermont AG hosting); check the current FTC page before
  relying on the wording.
- The FTC age-verification enforcement policy statement says the FTC will not
  bring COPPA enforcement for collecting information only to determine a user's
  age, without first getting verifiable parental consent, for mixed-audience and
  general-audience operators, under the conditions stated
  (https://search.ftc.gov/system/files/ftc_gov/pdf/coppa-age-verification-policy-statement.pdf).
  Its date and exact conditions were not checked in this pass.
- "Support for the internal operations" (16 CFR 312.2) covers activities such
  as maintaining or analyzing the functioning of the site, security, network
  communications and legal compliance. Such data may not be used "to contact a
  specific individual ... to amass a profile on a specific individual, or for any
  other purpose". This is the basis for arguing that cookieless analytics and
  error reports can be run without parental consent, if they are kept to these
  purposes. This argument has not been tested by a lawyer.
- Audio: 16 CFR 312.5(c)(9) lets an operator collect an audio file with a
  child's voice without prior parental consent only to respond to a child's
  specific request, with no other use, and with immediate deletion. The website
  does not collect audio (the browser's speech service receives it). The desktop
  app can save microphone audio, but only when the user opts in. If the site or
  the desktop app ever stores audio by default, transcripts or voice features,
  this exception would need to be analysed.

### 3.2 Other US federal and state law (not reviewed in this pass)

- California CCPA/CPRA: Cal. Civ. Code 1798.140(d) defines a "business" by
  (A) annual gross revenue above $25,000,000 (adjusted under 1798.199.95(d)), (B)
  buying, selling or sharing personal information of 100,000 or more consumers or
  households, or (C) deriving 50% or more of revenue from selling or sharing
  personal information
  (https://leginfo.legislature.ca.gov/faces/codes_displaySection.xhtml?lawCode=CIV&sectionNum=1798.140).
  A free, non-commercial site with no sale or sharing is probably below these
  thresholds. The adjusted revenue figure, and whether analytics vendors count
  as "sharing", were not checked.
- Other state children's privacy and age-appropriate design laws: not
  researched. Several states have such laws with different scopes and some have
  been challenged in court. Current status must be checked.
- The DOJ 2024 ADA Title II web rule (ada.gov) sets WCAG 2.1 Level AA for state
  and local government web content and apps. On 2026-04-20 DOJ published an
  interim final rule extending the compliance date to 2027-04-26 for public
  entities with 50,000 or more residents, and to 2028-04-26 for smaller entities
  (https://www.ada.gov/resources/2024-03-08-web-rule/). This rule applies to
  public entities. It does not directly bind a private student team, but a
  school or public body that links to or uses the site would be subject to it.
  Whether ADA Title III applies to a free private website was not checked.

## 4. European Union and EEA

### 4.1 GDPR territorial scope

Art. 3(2) (https://gdpr-info.eu/art-3-gdpr/): the GDPR applies to processing of
personal data of data subjects who are in the Union by a controller not
established there, where the activities relate to (a) "the offering of goods or
services ... to such data subjects in the Union" or (b) "the monitoring of their
behaviour as far as their behaviour takes place within the Union."

Recital 23 (https://gdpr-info.eu/recitals/no-23/) says that "the mere
accessibility of the controller's ... website in the Union ... is insufficient to
ascertain such intention", and that factors such as a language or currency used
in EU states with the possibility of ordering services, or mentioning users in
the Union, may show an intention to offer services there.

Analysis: a worldwide, free, English-language site with no EU targeting is
probably outside Art. 3(2)(a). Cookieless analytics that track visitors' behaviour
could bring the site within Art. 3(2)(b), so analytics is the main EU risk
factor. This needs a lawyer's view.

### 4.2 Children's consent (Art. 8 GDPR)

Art. 8(1) (https://gdpr-info.eu/art-8-gdpr/): where consent is the lawful basis
for an information society service offered directly to a child, the child must
be at least 16, or parental authorisation is needed. "Member States may provide
by law for a lower age ... not below 13 years." The applicable age depends on
the member state; which states lowered it was not checked. Art. 8 applies only if
the site processes personal data on the basis of consent.

### 4.3 ePrivacy Directive 2002/58/EC, Article 5(3)

Source: https://eur-lex.europa.eu/eli/dir/2002/58/oj/eng. Storing information
on, or accessing information stored in, a user's terminal equipment requires
clear and comprehensive information and an offer to refuse, unless the storage
is "strictly necessary in order to provide an information society service
explicitly requested by the subscriber or user".

Analysis: the localStorage preferences (`signify.speed`, `signify-style`) and
any age-gate flag stored in the browser fall under Art. 5(3). They may be
exempt if they are strictly necessary for a service the user explicitly asked
for. Whether a speed setting counts is a judgement call. Member states implement
this directive in national law (for example the UK PECR), and national
regulators interpret it. Not checked per country.

### 4.4 Other EU law not checked

- EU Accessibility Act (Directive (EU) 2019/882): not checked.
- Any national rules on minors' online services: not checked.

## 5. United Kingdom

- The ICO Age Appropriate Design Code (Children's code) applies to
  "information society services likely to be accessed by children" in the UK,
  including non-UK companies that process UK children's personal data. The ICO
  says that children under 18 are covered and that the code applies even if the
  service is not aimed at children
  (https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/childrens-information/childrens-code-guidance-and-resources/age-appropriate-design-code).
  The ICO also defines an information society service as normally provided "for
  remuneration". The site is free, so whether it is an   ISS at all is an open
  question for a lawyer. The ICO excerpt reviewed says that most for-profit
  services are ISS; it did not address how free, non-commercial services are
  treated.
- Under UK GDPR and PECR, the same analysis as in section 4 applies.

## 6. Hosting, speech and third parties

- GitHub Pages: the GitHub Pages page quoted in section 2 states that IP
  addresses are logged for security. The site's privacy page should say so.
  GitHub's terms on commercial use and usage limits were not retrieved from the
  page in this pass; the team should read them.
- Web Speech API: the spec says speech "might be sent to a remote server", and
  user agents are "encouraged to be transparent with users about where speech
  processing occurs". The site should tell users that speech may be processed by
  their browser's speech service.
- jsDelivr (three.js) and Google Fonts receive visitors' IP addresses and
  request headers when the page loads. Disclose them, or self-host the files.
- Third-party analytics would be a third party under COPPA ("release of personal
  information" needs a separate analysis). Self-hosted analytics avoids this.

## 7. Practical items the analysis points to (not legal advice)

1. Decide and document whether the site is "directed to children". Document
   the reasons.
2. The age screen is implemented on the website (a number is typed, nothing
   else is asked, and only the pass or block result is kept). It is self-declared.
   Whether a self-declared screen is enough for this site is a question for a
   lawyer. The privacy page says the answer is not checked.
3. Keep error and usage reports to the "internal operations" purposes; they are
   sent only after the age check, never contain sentence text, and keep IP
   addresses out of storage. Avoid third-party analytics and any profiling.
4. Keep speech processing in the browser; the website does not store audio. If
   audio is ever stored, the COPPA audio rules apply.
5. The desktop app's audio recording is opt-in and off by default, and is
   described in the README and the privacy page. Its retention is still manual:
   the user deletes the files in `recordings/`. No automatic deletion exists.
6. Publish a privacy notice that covers GitHub Pages logging, the speech service
   and third-party fonts and scripts.
7. Check the licence of the sign data before publishing the data on a public
   site. The licence notes are not reviewed in this note.

## 8. Open questions

1. Is the site "directed to children" under 16 CFR 312.2, given its subject
   and visual content?
2. The age screen asks for a whole number (0 to 120) and keeps only the result.
   Is that neutral enough under the FTC guidance, given that it can be bypassed?
3. Error and usage reporting exists as an option (see section 2). Does it count
   as "internal operations" under 16 CFR 312.2? Which retention and which vendor
   the team accepts is the team's decision.
4. Does the free service count as an "information society service" under the
   UK ICO code and under EU law?
5. Which EU member states' digital age of consent applies to visitors, if any
   EU visitors are expected?
6. Is any school, district or university going to use the site? If so, FERPA
   (US) and national school rules may apply, and Title II obligations may apply
   to the public body.
7. Does the desktop app transmit anything to the team or third parties? Not
   checked on the network.
8. Does the speech service disclosure satisfy the Web Speech spec and local
   law? Which vendor does each browser use?
9. Are there US state age-appropriate design or children's privacy laws that
   apply to a free site available nationwide? Current status not checked.
10. Does GitHub's terms restrict non-commercial use or some features of GitHub
    Pages? Not checked in this pass.
11. Is the sign data licence compatible with public redistribution?
12. Who is the responsible contact for legal requests and data subject rights?

## 9. Sources and access notes

| Source | URL | Result in this pass |
| --- | --- | --- |
| 16 CFR 312 (eCFR) | https://www.ecfr.gov/current/title-16/chapter-I/subchapter-C/part-312 | Read: definitions 312.2, 312.5(c)(9) |
| COPPA final rule amendments, 90 FR 16918 | https://www.federalregister.gov/documents/2025/04/22/2025-05904/childrens-online-privacy-protection-rule | Read: dates, compliance 2026-04-22 |
| FTC COPPA FAQ | https://www.ftc.gov/business-guidance/resources/complying-coppa-frequently-asked-questions | HTTP 404 when fetched. Copy read: https://ago.vermont.gov/sites/ago/files/wp-content/uploads/2018/02/FTC-Complying-with-COPPA_-Frequently-Asked-Questions.pdf (2018 copy, not the current FTC page) |
| FTC age-verification enforcement policy statement | https://search.ftc.gov/system/files/ftc_gov/pdf/coppa-age-verification-policy-statement.pdf | Seen in search result text; date and full text not checked |
| GDPR Art. 3 and Recital 23 | https://gdpr-info.eu/art-3-gdpr/ ; https://gdpr-info.eu/recitals/no-23/ | Read |
| GDPR Art. 8 | https://gdpr-info.eu/art-8-gdpr/ | Read |
| ePrivacy Directive 2002/58/EC | https://eur-lex.europa.eu/eli/dir/2002/58/oj/eng | Read: Art. 5(3) |
| ICO Children's code | https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/childrens-information/childrens-code-guidance-and-resources/age-appropriate-design-code | Seen in search result text; the specific "who does the code apply to" URL returned 404 on direct fetch |
| Cal. Civ. Code 1798.140 | https://leginfo.legislature.ca.gov/faces/codes_displaySection.xhtml?lawCode=CIV&sectionNum=1798.140 | Read: definition of business |
| DOJ ADA Title II web rule | https://www.ada.gov/resources/2024-03-08-web-rule/ | Read: WCAG 2.1 AA; 2026 interim final rule extension |
| W3C Web Speech API | https://webaudio.github.io/web-speech-api/ | Read: Privacy section on remote processing |
| GitHub Pages docs | https://docs.github.com/en/pages/getting-started-with-github-pages/about-github-pages | Read: IP logging statement; usage-limits section not returned |

Not accessed: GitHub Pages terms and acceptable use policy; state laws; ADA
Title III guidance; EU Accessibility Act; any national GDPR child-age list.
