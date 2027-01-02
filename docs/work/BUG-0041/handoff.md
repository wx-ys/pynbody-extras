## 2027-01-02 — Codex / initial review

- State in-progress. Branch codex/public-types-native-measurements from 2b2e0931. Fresh locked Python 3.11.15 environment with NumPy 2.3.5, pynbody 2.8.0 and a local native build.
- Reproduced all five annotation failures and the photometric validity and angle errors. The three signed integrals already give 10, 2 and 1 in the raw native, public and forced Python paths. Both ray directions preserve true corners and thin cells. The dynamic coverage factory and direct construction both give 0.5.
- Next add regression tests, address the annotation owners, refine ambiguous aperture moments, then check the internal cleanup and generated records.
