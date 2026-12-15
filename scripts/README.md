# TEP-ARP Scripts

## Analysis Pipeline

```bash
cd "TEP-ARP"
python3 scripts/run_pipeline.py
```

Options:
```bash
python3 scripts/run_pipeline.py --block I           # Run only Block I (steps 10-13)
python3 scripts/run_pipeline.py --step 23           # Run only step 23
python3 scripts/run_pipeline.py --continue-on-error # Don't stop on failures
```

The pipeline is deterministic: seeded where randomness enters (MCMC chains,
control-field placement). It requires live access to NED, Simbad, VizieR,
HEASARC, SkyView, and SDSS for the ingestion steps; every step fails loudly
when a required input is missing.

## Pipeline Structure

The pipeline consists of 39 registered steps in 5 blocks:

### Block 0: Data Ingestion & Target Catalog (Steps 00-05)
- `step_00_arp_pair_catalog.py` — Twelve discordant pairs with published redshifts, separations, and connection evidence
- `step_01_ned_redshift_verification.py` — NED redshift verification for all catalog members (archive values supersede literature where discrepant)
- `step_02_optical_imaging_ingestion.py` — SkyView DSS2 Red / SDSS r imaging per pair field
- `step_03_multiwavelength_manifest.py` — HEASARC (Chandra/XMM/ROSAT) and VizieR (NVSS/FIRST) coverage manifest
- `step_04_spectroscopic_ingestion.py` — SDSS spectroscopic ingestion and independent redshift measurement where spectra exist
- `step_05_redshift_independent_distances.py` — Redshift-independent host distances (Cosmicflows-4 / NED compilations) for the physical-scale tests

### Block I: TEP Formalism (Steps 10-13)
- `step_10_intrinsic_conformal_factor.py` — A_int(Q) = (1+z_G)/(1+z_Q) per pair; distance-independent diagnostic
- `step_11_redshift_decomposition.py` — Background vs intrinsic shear decomposition; Hubble distance-inflation factors
- `step_12_scalar_field_profiles.py` — Candidate A_int(x) profile families (exponential, tanh, Yukawa, nested wells)
- `step_13_proper_time_budget.py` — Clock-rate ratios and fictitious distance/lookback gaps

### Block II: Physical-Connection Evidence (Steps 20-29, 36, 42-45, 48)
- `step_20_bridge_morphology.py` — Archive-resolved companion axes; surface-brightness transects vs rotated controls; sign test, peak z, silhouette annulus
- `step_21_absorption_systems.py` — Published foreground-absorption and silhouette ordering evidence
- `step_22_quasar_galaxy_association.py` — Milliquas confirmed quasar-class counts around hosts vs seeded control fields; companions excluded (non-circular), inclusive counts alongside; member-level persistence to qso_field_members.csv
- `step_23_chance_alignment_probability.py` — Poisson chance-alignment probabilities per pair and joint, under SDSS and empirical densities; axis-corridor conditioning on morphology-claimed pairs; compact-subsample joint (theta < 300 arcsec) reported separately from wide-field systems; look-elsewhere search-volume correction P_cat(N) = prod_i[1-exp(-N p_i)]
- `step_24_forward_crosscorrelation.py` — Forward galaxy-quasar cross-correlation on the predefined 2MRS parent sample vs controls
- `step_25_satellite_redshift_asymmetry.py` — Satellite redshift asymmetry on Tully 2015 2MASS groups (Arp & Sulentic signature)
- `step_26_lens_magnification_budget.py` — SIS lensing magnification-bias budget: bounded correction to the joint P
- `step_27_geometric_coherence.py` — Structure tests the catalogue was not selected on: minor-axis anisotropy, radial redshift ordering, halo-scale clustering, paired-redshift excess, symmetric configurations, and X-ray-selection-aware repricing
- `step_28_archive_kinematic_audit.py` — Live audit of resolved-kinematics coverage (ESO MUSE/VIMOS/SINFONI/GIRAFFE, JWST IFU, MaNGA, fiber spectroscopy) with client-side in-cone filtering and program-level provenance
- `step_29_lya_forest_audit.py` — Ly-alpha forest path-length audit: per-companion forest-band coverage across SDSS/MAST/ESO/KOA gated by actual grating wavelength ranges and on-target slit requirements, plus a direct Lyman-confirmed forest census on the archived HST/COS spectra of 3C 232
- `step_36_lya_forest_census.py` — Archival census of the z = 2.114 NGC 7319 companion across SDSS, DESI-DR1, LAMOST and SPARCL, plus Keck slit-geometry forensics on the existing LRIS coverage
- `step_42_extended_forest_audit.py` — Unbiased all-sky forest audit: every z > 1.9 QSO spectrum within 100 arcsec of a 2MRS z < 0.05 galaxy is retrieved from SDSS SAS and its forest transmission measured against tau_eff(z); normal forests falsify proximity for that projection, anomalous transmission flags TEP-proximity candidates
- `step_43_keck_lris_ulx_verification.py` — Forensic re-reduction of the raw 2003 Keck/LRIS frames of the NGC 7319 z = 2.114 companion: arc dispersion, host-ISM + sky-line anchored flexure correction, per-frame line persistence, and red-arm C III] test
- `step_44_survey_erasure_audit.py` — Catalogue-level audit of where each companion survives or is erased in the survey chain: SDSS PhotoObj deblend status at companion coordinates, SpecObj coverage within 30" of companions and 3' of hosts, re-derived spectra of low-S/N pipeline-stamped redshifts (single degenerate feature, zWarning=0), NED coordinate/redshift integrity check, and JWST IFU s_region polygon distance for the NGC 7319 companion
- `step_45_candidate_sweep.py` — Perfect-pair candidate sweep in three channels: (A) DESI-DR1 zlya QSO catalogue cross-matched to 2MRS hosts at 100", spectra retrieved via SPARCL, forest transmission measured with the step_42 statistic; (B) UV-excess point-source census within 2' of each host with spectroscopy cross-check; (C) re-derivation of step_42 z-suspect spectra via multi-line scoring with forest re-measured at corrected redshift
- `step_48_falsification_adjudication.py` — Pair-level adjudication ledger separating decisive tests, non-discriminating archival coverage and untested pairs; de-duplicates repeated DESI projections and SDSS/DESI overlaps, excludes rejected catalogue redshifts from the strong-forest denominator, and reports the exact zero-event population bound

### Block III: Field-Gradient Inference (Steps 30-39, 49)
- `step_30_bridge_redshift_transect.py` — Four-point NGC 7603 transect fits across all profile families
- `step_31_mcmc_field_profile.py` — emcee MCMC posterior on nested-wells depths and shared width (Metropolis fallback)
- `step_32_pair_sample_statistics.py` — A_int distribution and separation-scaling statistics
- `step_33_residuals_analysis.py` — Weighted residuals, chi-squared, residual RMS, lag-1 autocorrelation, Lilliefors normality check
- `step_34_bayesian_model_selection.py` — dynesty nested-sampling evidence: nested-wells vs exponential/tanh/Yukawa families on the transect
- `step_35_well_depth_correlates.py` — Delta_phi_int vs archival observables (4XMM, 2RXS, FIRST, NVSS, DR16Q) across quasar-class companions
- `step_37_sdss_companion_asymmetry.py` — Survey-scale satellite redshift asymmetry on SDSS DR10 groups (Tempel et al. 2017) with volume-limited, dust, mock-interloper, spectroscopic-quality and spectral-class controls
- `step_38_xray_population_test.py` — X-ray-selected quasar overdensity on 2MRS parents, decomposed by pointed versus coverage-uniform RASS catalogue identifiers
- `step_39_temporal_well_solution.py` — Explicit temporal-well field solution: inward roll on the engine geometry with the established exterior boundary condition
- `step_49_emission_localization.py` — Emission-region localization: measured flagship line widths and the well-enclosure energetic ledger

### Block IV: Synthesis & Figures (Steps 40-41, 47)
- `step_40_falsification_summary.py` — Falsification summary for TEP proximity versus chance superposition, including the pointed-coverage-corrected X-ray joint probability
- `step_41_manuscript_figures.py` — Manuscript figures from all results

## Verification

```bash
python3 -m pytest scripts/tests/ -v
```

Offline tests re-derive the headline numbers from the processed tables:
conformal-factor arithmetic, Poisson chance-alignment probabilities under
both density assumptions, the look-elsewhere catalogue probability and its
5% crossover volume, transect knot arithmetic, profile boundary conditions,
MCMC posterior recovery of Delta_phi, falsification-table integrity, and
residual-diagnostic presence.

## PDF Generation

```bash
python3 scripts/generate_site_pdf.py
python3 scripts/generate_site_pdf.py --quality high --wait-time 10
```

Generates `G37-TEP-ARP-v0.5-Pasadena.pdf` from the built static site (root and
`site/public/docs/`). Requires the site to be built first (`cd site && npm run build`).

## Utilities

- `utils/logger.py` — TEPLogger: color-coded console + file logging
- `utils/plot_style.py` — Matplotlib style for consistent figures
- `utils/html_to_pdf.py` — HTML to PDF converter (Playwright)
- `utils/compress_pdf.py` — PDF compression
- `utils/process_pdf.py` — PDF metadata embedding
- `utils/setup_pdf_converter.sh` — Setup PDF converter dependencies
