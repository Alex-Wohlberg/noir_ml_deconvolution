# What each script in mycode is for

Made 29 December 2026 from the scripts' own first lines and their file dates; not checked line by line. Regenerate the raw list from `overnight/2026-12-28_plan/inventory_scripts.csv`.

**Do not move scripts out of this folder:** 147 import another one by plain name, Vista expects a flat folder, and frozen tests hold their paths.

## Start here
| Want to | Use |
|---|---|
| See what is known, tried and open | `docs/FINDINGS_2026-12-27.md`, then `docs/PROJECT.md` |
| Run the diffusion solver on the whole frame (Vista) | `crossband_eval.slurm`, which calls `run_cmd_fullframe.sh` and `admm_diffusion_deconvolve.py` |
| Solve a frame faster (one process, optional half precision) | `ONEPROC=1` in `run_cmd_fullframe.sh`, which calls `solve_frame.py`; `test_solve_frame.py` proves it equal |
| Test 145 iterations and half precision on the GPU | `fast/` (`RULES.md`, `push_fast.sh`, `fast_eval.slurm`, `bench_gpu.py`, `score_fast.py`) |
| One network for many PSFs and data sets (test) | `variable/` (`RULES.md`, `varfield.py`, `net.py`, `score.py`); second design `variable/g2/` (rejected); with the evidence fit `variable/ge/` (`final.py score` is the unspent look); real frames with a wider PSF `overnight/2026-12-29_night/realpsf/` |
| **Make the standard M32 star catalogue and CMD** (adopted 30 December 2026) | `make_catalogue.py`, writes `overnight/product/evidence/` |
| Find blended stars: network list plus evidence fit | `overnight/2026-12-29_night/evidence2/method.py` (`settings.json` holds every setting); its independent test `confirm/`, its critic `critic/`; `evidence/` is the first version |
| Train the two-filter network (Vista) | `train_crossband.slurm`, `train_crossband.py`, simulated sky in `starfield.py` (corrected sky: `overnight/retrain/starfield.py`) |
| Reproduce the rival | `rl_rival.py` |
| Make and score planted stars | `ast_make.py`, `overnight/planted/planted_make.py`; frozen scorer `overnight/retrain/score_retrain.py` |
| Combined method: small network finds, solver measures | `overnight/hybrid/` (`RULE.md`, `hybrid.py`, `test.py`, `cmd.py`) |
| Draw the CMD | `paper_benchmark/cmd/`, `overnight/hybrid/cmd.py`; detection in `cmd_forced.py` |
| Paper benchmark against PSF fitting | `paper_benchmark/README.md` |
| Check code before sending it to Vista | `preflight.sh`, `push_to_vista.sh` |

Status: **current** = used by the present work; **old** = a later script replaced it; blank = kept for reference.

## one-off probes, plots, launchers (63)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `push_to_vista.sh` | current | 2026-12-16 | yes | Push exactly what Vista needs for the CMD runs -- nothing more. |
| `preflight.sh` | current | 2026-09-19 | no | Pre-push check for the two-band training path. |
| `.launch_cmp435.sh` |  | 2026-09-15 | no | OUT-OF-BAND arm: the f555w prior on f435w sim patches. |
| `.launch_noaug435.sh` |  | 2026-09-15 | no | wait for the running cross-band arm so the two do not fight over 8 cores |
| `.launch_sim435.sh` |  | 2026-09-15 | no | A) identical to the settings the OLD (epoch-46) checkpoint failed under |
| `.launch_bm.sh` |  | 2026-09-12 | no |  |
| `.launch_ctl.sh` |  | 2026-09-12 | no |  |
| `m31_recon_errors.py` |  | 2026-09-09 | no | m31_recon_errors.py |
| `run_C_wide_256.sh` |  | 2026-09-08 | no | C_wide over 256 m31bK50 val patches, to support a WIDER magnitude axis. |
| `compare_cond_uncond_m32.py` |  | 2026-09-07 | no | compare_cond_uncond_m32.py |
| `run_ef_W_two_settings.sh` |  | 2026-09-07 | no | The W (wide + sky-aug) prior on the MEASURED m32 ef frame, at two solver |
| `compare_m32sim_patches.py` |  | 2026-09-05 | no | Side-by-side patch panels for the m32-sim arms. |
| `run_m32sim_arms.sh` |  | 2026-09-05 | no | Score the three new m32-sim arms against the standing m32 prior. |
| `compare_m31bK50_patches.py` |  | 2026-09-04 | no | Side-by-side patch panels for the m31bK50 arms. |
| `run_C_both_settings.sh` |  | 2026-09-04 | no | The fully-trained C_wide prior (epoch 527/1000, 4.235M params, 85-px RF) |
| `diag_gain_sky_fixedpoint.py` |  | 2026-09-03 | no | Is there any headroom in jointly optimizing (gain, sky) inside the ADMM? |
| `run_m31bK50_arms.sh` |  | 2026-09-03 | no | Solve the m31bK50 val patches with each of the three retrained priors. |
| `dataset_diagnostics.py` |  | 2026-09-02 | no | dataset_diagnostics.py |
| `diag_blend_information.py` |  | 2026-09-02 | no | diag_blend_information.py |
| `diag_fabrication.py` |  | 2026-09-02 | no | diag_fabrication.py |
| `diag_flux_cloud.py` |  | 2026-09-02 | no | diag_flux_cloud.py |
| `run_psf_envelope.sh` |  | 2026-09-02 | no | Re-measure everything after the conditioning-channel transcode fix |
| `patches_compare.py` |  | 2026-09-01 | no | Render observed / arm / arm / ... / truth from SAVED val_recon.npy files. |
| `probe_psf_conditioning.py` |  | 2026-09-01 | no | probe_psf_conditioning.py |
| `diag_scale_invariance.py` |  | 2026-08-31 | no | diag_scale_invariance.py |
| `tmin_analysis.py` |  | 2026-08-31 | no | Score the t_min arm on CONVERGENCE, not just final accuracy. |
| `plot_norm_skyaug_compare.py` |  | 2026-08-29 | no | Patch comparison across the four f555 ADMM arms. |
| `plot_patches.py` |  | 2026-08-29 | no | plot_patches.py |
| `bright_source_profile.py` |  | 2026-08-28 | no | bright_source_profile.py |
| `run_m32_32patch.sh` |  | 2026-08-28 | no | Two ADMM configs on the SAME 32 m32/klong val patches, so the patch panels |
| `show_pois_patches.py` |  | 2026-08-28 | no | Side-by-side panels for the Poisson sweep. |
| `compare_ef_all.py` |  | 2026-08-25 | no | compare_ef_all.py |
| `compare_ef_l160.py` |  | 2026-08-20 | no | compare_ef_l160.py |
| `m32_prior_domain_check.py` |  | 2026-08-19 | no | m32_prior_domain_check.py |
| `patch_diagnostics.py` |  | 2026-08-19 | no | patch_diagnostics.py |
| `probe_m32_denoisers.py` |  | 2026-08-19 | no | probe_m32_denoisers.py |
| `run_cond_transfer.py` |  | 2026-08-19 | no | run_cond_transfer.py |
| `analyze_halo.py` |  | 2026-08-18 | no | Measure the bright-source halo in one or more finished runs. |
| `compare_sky_psf.py` |  | 2026-08-18 | no | Side-by-side of the run_sky_vs_psf.sh 2x2, on matched corners. |
| `corner_match.py` |  | 2026-08-18 | no | Translate patch indices between two datasets cut from the same image pair. |
| `plot_recon.py` |  | 2026-08-18 | no | Re-plot a finished reconstruction from its saved .npy/.fits -- no re-solving. |
| `run_sky_vs_psf.sh` |  | 2026-08-18 | no | Controlled 2x2: does the bright-source smoothing come from the DATASET |
| `compare_solvers.py` |  | 2026-08-12 | no | compare_solvers.py |
| `cond_sample_linear.py` |  | 2026-08-12 | no | cond_sample_linear.py |
| `diag_clamp_jacobian.py` |  | 2026-08-12 | no | diag_clamp_jacobian.py |
| `flux_scatter.py` |  | 2026-08-08 | no | Per-star recovered flux vs true flux -- one panel per method, log-log, |
| `method_grid.py` |  | 2026-08-07 | no | method_grid.py |
| `run_inject_admm.sh` |  | 2026-08-07 | no | ADMM on the injected data dirs. ~70 min per seed (200 iters x 20 chain steps |
| `cond_sample_npy.py` |  | 2026-08-06 | no | cond_sample_npy.py |
| `ablate_run.py` |  | 2026-08-05 | no | Run one graikos_deconvolve config on grid_00002, score it with |
| `run_score.sh` |  | 2026-08-05 | no | Graikos score form (backprop through the net) with the UNCONDITIONAL model, |
| `run_score_probe.sh` |  | 2026-08-05 | no | Why is frac 0.1 WORSE than frac 0.3? Shorter budget, full solver logs kept, |
| `cond_sample.py` | old | 2026-08-03 | no | cond_sample.py |
| `alt_denoise_opt.py` |  | 2026-08-01 | no |  |
| `denoise_probe.py` |  | 2026-08-01 | yes | denoise_probe.py |
| `renorm_test.py` |  | 2026-07-31 | no | renorm_test.py |
| `convolve_compare.py` |  | 2026-07-23 | no | convolve_compare.py |
| `astro_transforms.py` |  | 2026-07-20 | yes | astro_transforms.py |
| `fits_to_npy.py` |  | 2026-07-13 | no | fits_to_npy.py -- load a FITS file as a numpy array, then export it. |
| `show_domains.py` |  | 2026-07-09 | no | show_domains.py |
| `compare_l2_poisson.py` |  | 2026-07-08 | no | compare_l2_poisson.py |
| `alt_denoise_pseudo.py` |  | 2026-06-27 | yes | SYNTAX ERROR inconsistent use of tabs and spaces in indentation (<unknown>, line 32) |
| `load_astro.py` |  | 2026-06-18 | no |  |

## solver (38)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `admm_diffusion_deconvolve.py` | current | 2026-12-25 | yes | admm_diffusion_deconvolve.py |
| `rl_rival.py` | current | 2026-12-23 | no | rl_rival.py |
| `admm_sweep_analyze.py` |  | 2026-12-19 | no | Rank ADMM sweep arms AGAINST the seed envelope, not against each other. |
| `run_admm_sweep.sh` |  | 2026-12-19 | no | Seeded one-at-a-time ADMM sweep on the full-frame two-band configuration. |
| `admm_tune.slurm` |  | 2026-09-07 | no | SBATCH -J admm_tune |
| `admm_tune_report.py` |  | 2026-09-07 | no | admm_tune_report.py -- read an admm_tune_sweep.sh grid the way it has to be read. |
| `admm_tune_sweep.sh` |  | 2026-09-07 | no | ADMM tuning sweep: is one denoising step enough, and what should rho be? |
| `admm_psf_cond.py` |  | 2026-09-02 | no | admm_psf_cond.py |
| `admm_scico_tune.py` |  | 2026-09-02 | no | admm_scico_tune.py |
| `dps_cond_m32.py` |  | 2026-09-02 | no | dps_cond_m32.py |
| `model_denoise.py` | current | 2026-08-31 | no | The conditional diffusion denoiser: loading it, and running it. |
| `red_pnp_deconvolve.py` | current | 2026-08-31 | no | red_pnp_deconvolve.py |
| `sdpnp_sweep.py` |  | 2026-08-31 | no | sdpnp_sweep.py |
| `admm_f555_skyaug.sh` |  | 2026-08-29 | no | Three-arm ADMM run: does training-time sky augmentation move the background |
| `admm_floor_sweep.sh` |  | 2026-08-28 | no | Drive the ADMM background floor to zero on the flat-background patches. |
| `dps_poisson_sweep.sh` |  | 2026-08-28 | no | Does a Poisson data term rescue the faint end of DPS? |
| `l1_deconvolve.py` |  | 2026-08-28 | no | l1_deconvolve.py |
| `dps_sweep_m32.sh` |  | 2026-08-27 | no | Sweep DPS guidance settings on m32, same data/operator/indices as |
| `admm_sweep_m32.py` |  | 2026-08-20 | no | admm_sweep_m32.py |
| `run_avglast_sweep.sh` |  | 2026-08-18 | no | Does iterate averaging kill the bright-source halo? |
| `admm_diffusion_linear.py` |  | 2026-08-12 | no | admm_diffusion_linear.py |
| `admm_scico.py` |  | 2026-08-12 | no | ADMM deconvolution with a conditional-diffusion prox prior, driven by SCICO. |
| `admm_tune.py` |  | 2026-08-08 | no | admm_tune.py |
| `deconv_diffusion_pnp.py` |  | 2026-08-08 | yes | deconv_diffusion_pnp.py   (rewired from deconv_sparse_03.py) |
| `run8.sh` |  | 2026-08-08 | no | Test Polyak averaging of the final K z-iterates (stage 8 sweep). |
| `run_red_pnp.sh` |  | 2026-08-06 | no | Run RED/PnP deconvolution with the trained conditional diffusion model on the |
| `solver_metrics.py` | current | 2026-08-06 | no | solver_metrics.py |
| `cond_pnp_alternate.py` |  | 2026-08-05 | no | cond_pnp_alternate.py |
| `graikos_deconvolve.py` |  | 2026-08-05 | no | graikos_deconvolve.py |
| `pnp_deconvolve.py` |  | 2026-08-05 | no | pnp_deconvolve.py |
| `sgpnp_deconvolve.py` |  | 2026-08-01 | no | sgpnp_deconvolve.py |
| `graikos_deconv.py` | old | 2026-07-30 | no | graikos_deconv.py |
| `hybrid_prox_sweep.py` |  | 2026-07-29 | no | hybrid_prox_sweep.py |
| `deconv_sparse_03.py` | old | 2026-07-24 | no |  |
| `run_pnp.sh` |  | 2026-07-23 | no | run_pnp.sh -- PnP-PGD with clustering penalty |
| `sparse_deconvolve.py` | old | 2026-07-23 | no | sparse_deconvolve.py |
| `dps_deconvolve.py` |  | 2026-07-20 | no | dps_deconvolve.py |
| `poisson_pnp_deconvolve.py` |  | 2026-07-16 | yes | poisson_pnp_deconvolve.py |

## scoring / crowding (36)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `plot_crowd_completeness.py` | current | 2026-09-19 | no | plot_crowd_completeness.py |
| `ef_patch_panels.py` |  | 2026-09-09 | no | One three-panel PNG per ef patch: ef input / l160 / ADMM diffusion recon. |
| `lumfunc_crowding_compare.py` | current | 2026-09-09 | no | lumfunc_crowding_compare.py |
| `build_fig14_from_data.py` |  | 2026-09-08 | no | build_fig14_from_data.py |
| `completeness_from_catalogue.py` |  | 2026-09-08 | no | completeness_from_catalogue.py |
| `overlay_recon_on_crowding.py` |  | 2026-09-08 | no | overlay_recon_on_crowding.py |
| `score_recon.py` |  | 2026-09-07 | no | score_recon.py |
| `cat_common_threshold.py` |  | 2026-09-05 | no | Catalogue completeness for the m32 sim at a COMMON ABSOLUTE threshold. |
| `ef_zoom_patches.py` |  | 2026-09-05 | no | Zoomed patch cutouts of an ef reconstruction against l160 -- not a mosaic. |
| `score_m32sim_arms.sh` |  | 2026-09-05 | no | Score the four m32-sim arms produced by run_m32sim_arms.sh. |
| `score_m32sim_catalogue.sh` |  | 2026-09-05 | no | Score every m32-sim arm against the SIMULATION'S OWN INPUT CATALOGUE |
| `crowding_check.py` |  | 2026-09-01 | no | crowding_check.py |
| `ef_lumfunc_compare.py` |  | 2026-09-01 | no | ef_lumfunc_compare.py |
| `ef_zoom_gallery.py` |  | 2026-09-01 | no | Multiple zoom crops of the ef reconstructions, linear or asinh. |
| `ef_norm_compare.sh` |  | 2026-08-29 | no | Run the session's best f555 checkpoints on the MEASURED m32 ef frame and |
| `ef_patch_gallery.py` |  | 2026-08-29 | no | Per-patch comparison of the ef reconstructions against l160. |
| `full_benchmark.sh` |  | 2026-08-29 | no | Full m32 benchmark with --sparse-tau 2.0 as the ADMM default. |
| `score_global_vs_patchwise.py` |  | 2026-08-29 | no | Score the GLOBAL 512x512 deconvolution through compare_ef_all's metric path. |
| `score_m32_32patch.py` |  | 2026-08-28 | no | Score the m32_32patch runs through admm_sweep_m32's exact metric path. |
| `ef_lumfunc_all.py` |  | 2026-08-26 | no | ef_lumfunc_all.py |
| `ef_crowding_check.py` |  | 2026-08-20 | no | ef_crowding_check.py |
| `estimate_epsf_blind.py` |  | 2026-08-12 | no | Measure the deconvolution kernel from the OBSERVED image alone -- no truth. |
| `final_photometry.py` |  | 2026-08-12 | no | final_photometry.py |
| `inject_final.py` |  | 2026-08-12 | no | inject_final.py |
| `photometry_benchmark.py` | current | 2026-08-12 | no | photometry_benchmark.py |
| `photometry_diagrams.py` |  | 2026-08-12 | no | photometry_diagrams.py |
| `completeness_vs_magerr.py` |  | 2026-08-07 | no | completeness_vs_magerr.py |
| `final_out_fits.py` |  | 2026-08-07 | no | Unpack final_out/final_recons.npz into per-method FITS directories so the |
| `final_photometry_table.py` |  | 2026-08-07 | no | Pooled detection + photometry table for the final_out reconstructions. |
| `inject_make.py` |  | 2026-08-07 | no | Build a synthetic data directory with ARTIFICIAL STARS injected, so that |
| `inject_score.py` |  | 2026-08-07 | no | Score artificial-star runs: completeness and photometry against a catalogue |
| `benchmark_eval.py` | current | 2026-08-05 | no | benchmark_eval.py |
| `injection_completeness.py` |  | 2026-08-04 | no | injection_completeness.py |
| `multipatch_eval.py` |  | 2026-07-23 | no | multipatch_eval.py |
| `estimate_true_psf.py` |  | 2026-07-21 | no | estimate_true_psf.py |
| `photometry_compare.py` |  | 2026-07-21 | yes | photometry_compare.py |

## two-band CMD (35)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `run_cmd_fullframe.sh` | current | 2026-12-25 | yes | FULL-FRAME two-band reconstruction -- the 16x more data the 512^2 cut leaves |
| `cmd_averaged.py` |  | 2026-12-24 | no | cmd_averaged.py |
| `cmd_before_after.py` |  | 2026-12-22 | no | cmd_before_after.py |
| `cmd_fullframe.slurm` |  | 2026-12-22 | yes | SBATCH -J cmd_fullframe |
| `make_band_patches.py` | current | 2026-12-22 | no | make_band_patches.py |
| `snr_floor.py` |  | 2026-12-22 | no | snr_floor.py |
| `tile_edge_test.py` |  | 2026-12-22 | no | tile_edge_test.py |
| `fit_linear_registration.py` |  | 2026-12-16 | no | Fit a MAGNITUDE-DEPENDENT registration, not just a constant, and measure |
| `lf_bright_deficit.py` |  | 2026-12-16 | no | Why do we find 5-7% FEWER sources than the reference at m555 20.0-20.5? |
| `cmd_absolute_zeropoint.py` |  | 2026-12-15 | yes | cmd_absolute_zeropoint.py |
| `cmd_cut_fairness.py` |  | 2026-12-15 | yes | cmd_cut_fairness.py |
| `cmd_cut_sweep.py` |  | 2026-12-15 | yes | cmd_cut_sweep.py |
| `cmd_forced.py` | current | 2026-12-15 | yes | cmd_forced.py |
| `cmd_matched_depth_audit.py` |  | 2026-12-15 | yes | cmd_matched_depth_audit.py |
| `cmd_shared_limit.py` |  | 2026-12-15 | yes | cmd_shared_limit.py |
| `cmd_unmatched_significance.py` |  | 2026-12-15 | yes | cmd_unmatched_significance.py |
| `cmd_zp_apportion.py` |  | 2026-12-15 | yes | cmd_zp_apportion.py |
| `diag_f435w_overflux.py` |  | 2026-12-15 | yes | Where does the F435W 15.9% flux excess come from? |
| `rederive_sky_fluxsum.py` |  | 2026-12-15 | yes | Re-derive (G, sky) without the block-mean smoothing, then re-run the flux-sum test. |
| `cmd_fullframe_diagnose.py` |  | 2026-09-29 | no | Where does the full-frame CMD gain, and where does it still lose? |
| `cmd_full_depth.py` |  | 2026-09-16 | no | Full-range CMD + luminosity function, from an existing cmd_forced.py run. |
| `cmd_two_band.py` | current | 2026-09-12 | yes | cmd_two_band.py |
| `run_cmd_confirmed.sh` |  | 2026-09-12 | no | Two-band shared-wide-prior run using ADMM settings COPIED VERBATIM from runs |
| `chain_confirmed.sh` |  | 2026-09-11 | no | Wait for the ef200x4 arm, then run c1000x1 -- the two configs named as |
| `cmd_quality_figure.py` |  | 2026-09-11 | no | cmd_quality_figure.py |
| `run_cmd_wide_v2.sh` |  | 2026-09-11 | no | Second pass of the shared-wide-prior two-band run. TWO changes from |
| `cmd_compare_arms.py` |  | 2026-09-10 | no | cmd_compare_arms.py |
| `cmd_forward_residual.py` |  | 2026-09-10 | no | cmd_forward_residual.py |
| `cmd_patch_panels.py` |  | 2026-09-10 | no | cmd_patch_panels.py |
| `diag_bright_scatter.py` |  | 2026-09-10 | no | diag_bright_scatter.py |
| `fit_zp_lf_match.py` |  | 2026-09-10 | no | fit_zp_lf_match.py |
| `run_brightscatter_ab.sh` |  | 2026-09-10 | no | A/B for the BRIGHT-END SCATTER, patches 0:32. |
| `run_cmd_bands.sh` |  | 2026-09-10 | no | Two-band ADMM reconstruction of the M32 HRC field, for the colour-magnitude |
| `run_cmd_wide_shared.sh` |  | 2026-09-10 | no | ONE prior, BOTH bands -- the symmetry experiment. |
| `score_bright_ab.py` |  | 2026-09-10 | no | score_bright_ab.py |

## band / simulator gap (31)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `sim_make.py` |  | 2026-12-24 | no | sim_make.py |
| `sim_score.py` |  | 2026-12-24 | no | sim_score.py [--ours DIR] |
| `band_registration.py` | current | 2026-12-22 | no | band_registration.py |
| `check_scale_fix.py` | current | 2026-12-22 | no | check_scale_fix.py |
| `check_scale_fix_detail.py` |  | 2026-12-22 | no | check_scale_fix_detail.py |
| `domain_shift_arms.py` |  | 2026-12-22 | no | domain_shift_arms.py |
| `noise_spectrum_gap.py` |  | 2026-12-22 | no | noise_spectrum_gap.py |
| `population_gap.py` |  | 2026-12-22 | no | population_gap.py |
| `real_scaling_check.py` |  | 2026-12-22 | no | real_scaling_check.py |
| `scale_bug_arms.py` |  | 2026-12-22 | no | scale_bug_arms.py |
| `scale_bug_paired.py` |  | 2026-12-22 | no | scale_bug_paired.py |
| `psf_spatial_variation.py` |  | 2026-12-19 | no | Is the real m32 PSF spatially variable ENOUGH to be learnable? |
| `sim_real_noise_gap.py` |  | 2026-12-19 | no | How far is the m32 simulator's noise from the real frame's, per band? |
| `sim_truth_eval.py` |  | 2026-12-17 | no | Score a reconstruction against the m32-sim CATALOGUE truth: flux, position, CMD. |
| `characterize_sim.py` |  | 2026-12-15 | yes | Recover a simulator's conventions from its artifacts alone. |
| `sim_noise_clean.py` |  | 2026-12-15 | yes | Noise law and truth-sharpness, measured where NO model error can contaminate. |
| `band_colour_probe.py` |  | 2026-09-21 | no | Per-source B-V error -- the one measurement that tests why we train jointly. |
| `band_tmax_matched.py` |  | 2026-09-21 | no | Real vs FALSE detections per band -- the column guidance_probe.py is missing. |
| `fixed_point_probe.py` |  | 2026-09-20 | no | //D(x) - x// on TRUE patches: is the denoiser a fixed point on the sharp manifold? |
| `guidance_probe.py` |  | 2026-09-20 | no | Is classifier-free guidance a working source-count dial on these checkpoints? |
| `band_norm_landing.py` |  | 2026-09-16 | no | Where does F435W data LAND in each prior's input range? |
| `band_traindata_probe.py` |  | 2026-09-16 | no | What in the TRAINING SETS makes the f435w prior over-count and the f555w one under-count? |
| `cmp_prior_patches.py` |  | 2026-09-16 | no | Side-by-side patches: in-band (f435w) vs out-of-band (f555w) prior, same data. |
| `common_norm_fit.py` |  | 2026-09-16 | no | Fit ONE asinh map for both bands, choose beta by measuring its cost, and verify. |
| `common_norm_plan.py` |  | 2026-09-16 | no | What a COMMON asinh map would do to the two bands -- the numbers behind step 1. |
| `domain_gap_affine.py` |  | 2026-09-15 | no | Is the B-band conditioning gap a fixable SCALE, or a different shape? |
| `domain_gap_probe.py` |  | 2026-09-15 | no | The PSF is not the train/measure mismatch. What is? |
| `domain_gap_source.py` |  | 2026-09-15 | no | Where does the F435W 0.795 z-compression come from? |
| `psf_band_mismatch.py` |  | 2026-09-15 | no | Is the training PSF the same kernel as the measured PSF, per band? |
| `sim_catalogue_eval.py` |  | 2026-08-26 | no | sim_catalogue_eval.py |
| `sim_indomain_report.py` |  | 2026-08-21 | no | sim_indomain_report.py |

## training / data making (31)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `train_conditional_diffusion.py` | current | 2026-12-25 | yes | train_conditional_diffusion.py |
| `probe_t_utilisation.py` |  | 2026-12-17 | no | Go/no-go for timestep loss reweighting (Min-SNR / EDM style). |
| `degrade_truth_lanczos.py` |  | 2026-12-15 | yes | Degrade a delta-render truth with the same lanczos3 resampling the M31f11 |
| `loss_headroom_probe.py` |  | 2026-12-15 | no | Is there ANY headroom in reweighting the training loss?  A direct test. |
| `tweedie_aux.py` |  | 2026-11-17 | no | Tweedie deviance as an auxiliary x0-space term, and the test that decides |
| `tweedie_probe.py` |  | 2026-11-17 | no | Is the IDEAL image actually Tweedie-distributed, and what is the variance power p? |
| `train_f435w_wide.sh` |  | 2026-09-11 | no | Train the F435W twin of ckpt_m32sim_f555w_wide -- the 4.235M-parameter, |
| `train_m32sim_wide.sh` |  | 2026-09-04 | no | Wide conditional prior on the M32 F555W simulation. |
| `train_m31bk50_sweep.sh` |  | 2026-09-03 | no | Retrain the conditional prior on m31bK50 with the current recipe. |
| `arch_ab_diagnose.py` |  | 2026-09-01 | no | flat-normless vs unet-b32 as ADMM priors: convergence and crowded photometry. |
| `gen_psf_bank_data.py` |  | 2026-09-01 | no | gen_psf_bank_data.py |
| `psf_cond_denoiser.py` |  | 2026-09-01 | no | psf_cond_denoiser.py |
| `arch_ab_train.sh` |  | 2026-08-31 | no | flat vs unet A/B on m32_sim_f555w -- TRAINING side, run on Vista. |
| `cond_denoiser.py` |  | 2026-08-31 | no | cond_denoiser.py |
| `flat_prior.py` |  | 2026-08-31 | no | flat_prior.py |
| `make_ceiling_data.py` |  | 2026-08-31 | no | Build the CEILING dataset: the truth through the exact forward model, noiseless. |
| `train_psf_conditional_diffusion.py` |  | 2026-08-31 | no | train_psf_conditional_diffusion.py |
| `train_conditional_flow.py` |  | 2026-08-28 | no | train_conditional_flow.py |
| `run_train_norm_ablation.sh` |  | 2026-08-25 | no | GroupNorm ablation: train the SAME conditional DDPM twice, differing only in |
| `make_ef_patches.py` |  | 2026-08-21 | no | make_ef_patches.py |
| `run_train_ef_l160.sh` |  | 2026-08-20 | no | Train the conditional DDPM on the ef/l160 pair — the m32 dataset whose IDEAL |
| `add_noise_floor.py` |  | 2026-08-18 | no | Give a sparse ideal the same noise floor the reference ideal has. |
| `fix_ideal_beta.py` |  | 2026-08-18 | no | Repair the asinh beta of a generated dataset whose ideal is sparse. |
| `train_conditional_diffusion_linear.py` |  | 2026-08-17 | yes | train_conditional_diffusion_linear.py |
| `gen_data_linear.py` |  | 2026-08-13 | no | Generate a LINEAR-domain patch dataset plus the asinh stretch used as a LOSS. |
| `run_train_raw.sh` |  | 2026-08-13 | no | Train the conditional DDPM on the RAW-target dataset (config_raw.yaml), |
| `run_gen_linear_p100.sh` |  | 2026-08-12 | no | Generate the linear-domain patch dataset at anchor_percentile 100.0. |
| `run_train_linear_p100.sh` |  | 2026-08-12 | yes | Train the conditional DDPM on the anchor-100 linear dataset, asinh-domain loss. |
| `flat_cnn_diffusion.py` |  | 2026-07-30 | yes | flat_cnn_diffusion.py |
| `train_sharp_prior.py` |  | 2026-07-20 | no | train_sharp_prior.py |
| `flat_cnn_diffusion_WRONG.py` | old | 2026-07-09 | no | sample_diffusion.py -- unconditional sampling from the trained flat-CNN diffusion model. |

## two-filter network (cross/solo) (20)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `crossband_eval.slurm` | current | 2026-12-26 | no | SBATCH -J xb_eval |
| `sim_counts.py` |  | 2026-12-26 | no | sim_counts.py [FAINT_SCALE EXTRA]      does starfield.py contain as many stars as the real frames? |
| `xb_avg.py` | current | 2026-12-26 | no | xb_avg.py {build NAME/score/n/scatter/bright}     the four-run average of cross against the rival |
| `xb_avg_more.py` |  | 2026-12-26 | no | xb_avg_more.py {why/pull/bright}: follow-ups on the four-run average (see xb_avg.py). |
| `xb_bright.py` |  | 2026-12-26 | no | Do the retrained models keep the light of the brightest F555W stars? Flux in a 9x9 px box / rival's, clean fra |
| `xb_bright_cause.py` |  | 2026-12-26 | no | What makes cross smear bright F555W stars? Same network, right vs wrong other-filter tile (wrong = rolled by 3 |
| `xb_cmd.py` |  | 2026-12-26 | no | xb_cmd.py |
| `xb_cmd_avg4.py` |  | 2026-12-26 | no | xb_cmd_avg4.py |
| `xb_cmd_before_after.py` |  | 2026-12-26 | no | xb_cmd_before_after.py |
| `xb_colour_test.py` |  | 2026-12-26 | no | Is the difference in colour error between two methods real? Paired bootstrap on common recovered stars (equal  |
| `xb_extra.py` |  | 2026-12-26 | no | xb_extra.py {why/seed ARM/ens NAME=ARM+ARM,...}      follow-ups to xb_score.py |
| `xb_patches.py` |  | 2026-12-26 | no | xb_patches.py |
| `xb_refit.py` | current | 2026-12-26 | no | xb_refit.py {fit METHOD SEED/score}       METHOD: cross, solo, old, rival;  SEED: 0 = clean frame |
| `xb_score.py` | current | 2026-12-26 | no | xb_score.py {score/robust 0/robust 0.7/colour}   (set XB_CACHE to a folder for the saved catalogues) |
| `xb_smear.py` |  | 2026-12-26 | no | Where does the light of the bright F555W stars that cross dims go? Growth of light with box size, centred on t |
| `push_crossband.sh` |  | 2026-12-25 | no | Send the two-band training and test code to Vista (code only, ~2 MB). Run it yourself (MFA). |
| `starfield.py` | current | 2026-12-25 | no | starfield.py |
| `starlist_make.py` | current | 2026-12-25 | no | starlist_make.py |
| `train_crossband.py` | current | 2026-12-25 | no | train_crossband.py |
| `train_crossband.slurm` | current | 2026-12-25 | no | SBATCH -J crossband |

## artificial stars, real frame (14)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `gain_paired.py` |  | 2026-12-25 | no | gain_paired.py |
| `ast_diagnose.py` | current | 2026-12-24 | no | ast_diagnose.py {robust/why/seed} |
| `ast_forced.py` |  | 2026-12-24 | no | ast_forced.py [ours_seeds] |
| `gain_conflict.py` |  | 2026-12-24 | no | gain_conflict.py |
| `gain_sim.slurm` |  | 2026-12-24 | no | SBATCH -J gain_sim |
| `push_gain.sh` |  | 2026-12-24 | no | Send the simulated tiles (67 MB) and the pre-retraining test job to Vista. Run it yourself (MFA). |
| `ast_fullframe.slurm` |  | 2026-12-23 | no | SBATCH -J ast_fullframe |
| `ast_make.py` | current | 2026-12-23 | no | ast_make.py |
| `ast_score.py` | current | 2026-12-23 | no | ast_score.py |
| `ast_seeds.slurm` |  | 2026-12-23 | no | SBATCH -J ast_seeds |
| `push_ast.sh` |  | 2026-12-23 | no | Send the artificial-star tiles and job script to Vista. Run it yourself (MFA). |
| `push_seeds.sh` |  | 2026-12-23 | no | Send the repeat-seed job script to Vista (the tiles are already there). Run it yourself (MFA). |
| `depth_vonly.py` |  | 2026-12-22 | no | depth_vonly.py |
| `faint_audit_real.py` |  | 2026-12-22 | no | faint_audit_real.py |

## mnist / first lessons (9)
| Script | Status | Last changed | In git | What it says it does |
|---|---|---|---|---|
| `diffusion_crash_course.py` |  | 2026-08-31 | no | diffusion_crash_course.py -- a runnable, section-by-section tour of the |
| `view_noised.py` |  | 2026-08-01 | no | view_noised.py |
| `sample_diffusion.py` |  | 2026-07-20 | no | sample_diffusion.py -- unconditional sampling from the trained flat-CNN diffusion model. |
| `CNN_diffusion_train.py` |  | 2026-07-01 | no | flat_cnn_diffusion.py |
| `MINST_basic_train.py` |  | 2026-07-01 | no | diffusion_min.py |
| `test_ddpm.py` |  | 2026-07-01 | no | Test a trained DDPM by denoising a specific image. |
| `ddpm_mnist_claude.py` |  | 2026-06-30 | no | Minimal from-scratch DDPM on MNIST. |
| `diffusion_train.py` |  | 2026-06-29 | yes | --- pick the best available backend; falls back to CPU if no GPU --- |
| `unet.py` |  | 2026-06-23 | no | U-Net for image deblurring (Phase 2 baseline). |
