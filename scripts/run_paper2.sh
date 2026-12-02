#!/usr/bin/env bash
# =============================================================================
# Paper 2: everything that is still to be run with the existing code.
#   A  TTTEEE and the dependence of k on noise / l_max      (predictions only)
#   B  FG2021 horizons: Fisher predictions (quadrants, discs, TT and TTTEEE)
#   C  FG2021 horizons: simulations, nonlinear fits, closure of the inverse problem
#   D  Eq. (4), ln theta_* maps, injection-recovery            (observational)
#   P  optional robustness check for paper 1 (k vs seam / band width)
#
# Usage (from the repository root):
#   bash scripts/run_paper2.sh A            # every step of block A, in order
#   bash scripts/run_paper2.sh A1 B3 C1     # selected steps
#   bash scripts/run_paper2.sh list         # list the steps
# Long steps (C*) are better launched with nohup:
#   nohup bash scripts/run_paper2.sh C > logs/paper2_C.out 2>&1 &
#
# Every python call writes its own log next to its results (results/...). Steps are
# independent unless stated ("needs ..."). Outputs never overwrite paper-1 results:
# the data mode, blend and disc radii are part of the file names, except for the
# minuit fits, which are renamed to *_minuit (see keep_fit below).
# =============================================================================
set -euo pipefail

PY=${PY:-python}
RES=${RES:-results}                       # = [paths] results_dir of the configs
CFG=configs/paper.toml                    # hemispheres / quadrants, mask H6V6
DCFG=configs/discs.toml                   # discs, Planck common mask
FG="--disc_radius 60 70 40"               # FG2021 horizon radii (Sec. 3.2, Fig. 31)
B1="--blend 1"                            # discs: smaller stitching deficit (eps ~5% at 3 deg)
QUAD="--layout quad --regions fiducial H1 H3 H2"   # NE=PR3, NW=H1, SE=H3, SW=H2

say() { printf '\n=== [%s] %s  (%s)\n' "$1" "$2" "$(date '+%F %T')"; }

# minuit and linear fits write the same file name: keep the linear one as *_lin and
# store the minuit one as *_minuit
keep_fit() {   # keep_fit <glob of the .npz/.log stem without extension> <suffix>
    local pat=$1 suf=$2 f
    for f in $pat.npz $pat.log; do
        [ -f "$f" ] && cp "$f" "${f%.*}_${suf}.${f##*.}"
    done
    return 0
}

# ----------------------------------------------------------------------------- A
# A: hemisphere scans (North = fiducial, 25 Souths), prediction only, ~0.5-1 h each.
A1() { say A1 "TT with Planck-like noise (separates noise in TT from adding polarization)"
       $PY scripts/run_prediction.py --config $CFG --scan --binning theory --noise planck; }
A2() { say A2 "polarization only, TE+EE, without and with noise"
       $PY scripts/run_prediction.py --config $CFG --scan --spectra TE EE
       $PY scripts/run_prediction.py --config $CFG --scan --spectra TE EE --noise planck; }
A3() { say A3 "TT: k vs l_max of the analysis (1000, 2000; 1536 already done)"
       $PY scripts/run_prediction.py --config $CFG --scan --binning theory --lmax_analysis 1000
       $PY scripts/run_prediction.py --config $CFG --scan --binning theory --lmax_analysis 2000; }
A4() { say A4 "TTTEEE Planck: k vs l_max of TE/EE (1000, 2000; 1536 already done)"
       $PY scripts/run_prediction.py --config $CFG --scan --spectra TT TE EE --noise planck --lmax_pol 1000
       $PY scripts/run_prediction.py --config $CFG --scan --spectra TT TE EE --noise planck --lmax_pol 2000
       $PY scripts/run_prediction.py --config $CFG --scan --spectra TT TE EE --noise planck \
           --lmax_analysis 2000 --lmax_pol 2000; }
A5() { say A5 "comparison figures (one per geometry key, i.e. per l_max of TT)"
       $PY scripts/plot_spectra_compare.py --config $CFG
       $PY scripts/plot_spectra_compare.py --config $CFG --lmax_analysis 1000
       $PY scripts/plot_spectra_compare.py --config $CFG --lmax_analysis 2000; }

# ----------------------------------------------------------------------------- B
# B: FG horizons, Fisher predictions (single skies), ~20-30 min each.
B1() { say B1 "discs, FG radii, blend 1, TT (Gaussian covariance: no sims needed yet)"
       $PY scripts/run_prediction.py --config $DCFG $FG $B1 --covariance gaussian
       $PY scripts/run_prediction.py --config $DCFG $FG $B1 --covariance gaussian --regions FGall H1 H2 H3; }
B2() { say B2 "discs, FG radii, blend 1, TTTEEE without and with noise"
       $PY scripts/run_prediction.py --config $DCFG $FG $B1 --spectra TT TE EE
       $PY scripts/run_prediction.py --config $DCFG $FG $B1 --spectra TT TE EE --noise planck; }
B3() { say B3 "quadrants, TTTEEE without and with noise (TT linear+sims already done)"
       $PY scripts/run_prediction.py --config $CFG $QUAD --spectra TT TE EE
       $PY scripts/run_prediction.py --config $CFG $QUAD --spectra TT TE EE --noise planck; }
B4() { say B4 "quadrants, nonlinear (minuit) zero-noise fit, sims covariance (cached)"
       local stem="$RES/prediction/pred_fiducial_H1_H3_H2_*_quad_l00_independent_sims"
       keep_fit "$stem" lin
       $PY scripts/run_prediction.py --config $CFG $QUAD --fit minuit
       keep_fit "$stem" minuit; }

# ----------------------------------------------------------------------------- C
# C: simulations. Each run_asymmetry is ~5-8 h (1000 mixed + 2x1000 stitched nulls,
# and the isotropic common-mask sims the first time they are needed).
C1() { say C1 "sims: discs, FG radii, blend 1, R = PR3"
       $PY scripts/run_asymmetry.py --config $DCFG $FG $B1; }
C2() { say C2 "prediction on the C1 geometry with the sims covariance, linear and minuit (needs C1)"
       local stem="$RES/prediction/pred_fiducial_H1_H2_H3_*_blend1_*discs3r70_*_independent_sims"
       $PY scripts/run_prediction.py --config $DCFG $FG $B1
       keep_fit "$stem" lin
       $PY scripts/run_prediction.py --config $DCFG $FG $B1 --fit minuit
       keep_fit "$stem" minuit; }
C3() { say C3 "inverse problem on the C1 geometry: R such that the global fit = PR3 (needs C1 sims)"
       $PY scripts/solve_region.py --config $DCFG $FG $B1 --regions '?' H1 H2 H3 --solve R --target baseline; }
C4() { say C4 "closure test: sims with the solved R; the global fit must return the baseline (needs C3)"
       local spec
       spec=$($PY - <<EOF
import glob, os, numpy as np
f = max(glob.glob("$RES/solve_region/solve_discs_R_baseline_*blend1*discs3r70*.npz"), key=os.path.getmtime)
print(str(np.load(f, allow_pickle=True)["spec"]))
EOF
)
       echo "solved R: $spec"
       $PY scripts/run_asymmetry.py --config $DCFG $FG $B1 --regions "$spec" H1 H2 H3; }
C5() { say C5 "OPTIONAL closure test for the quadrants (NE needs H0 = 56.5: illustrative only)"
       local spec
       spec=$($PY -c "import glob,os,numpy as np; f=max(glob.glob('$RES/solve_region/solve_quad_NE_baseline_*.npz'),key=os.path.getmtime); print(str(np.load(f,allow_pickle=True)['spec']))")
       $PY scripts/run_asymmetry.py --config $CFG --layout quad --regions "$spec" H1 H3 H2; }

# ----------------------------------------------------------------------------- D
# D: observational. D1-D3 need nothing; D4 needs your disc fits (T2025 pipeline).
D1() { say D1 "Eq. (4) vs exact: parts 0 and 1 (part 2 runs if [observational] discfits is set)"
       $PY observational/run_check_eq4.py --config $CFG; }
D2() { say D2 "expected 60 deg-disc maps of the injected horizons (FG radii; R = FGall and PR3)"
       $PY observational/run_injection_truth.py --config $DCFG $FG $B1 --regions FGall H1 H2 H3
       $PY observational/run_injection_truth.py --config $DCFG $FG $B1 --regions fiducial H1 H2 H3; }
D3() { say D3 "maps for injection-recovery with the T2025 disc pipeline: horizons + paired null"
       $PY scripts/make_mixed_maps.py --config $DCFG $FG $B1 --nmaps 100
       $PY scripts/make_mixed_maps.py --config $DCFG $FG $B1 --nmaps 100 \
           --regions fiducial fiducial fiducial fiducial; }
D4() { say D4 "ln theta_* maps and Eq. (4) maps from disc fits (needs [observational] discfits)"
       $PY observational/run_theta_maps.py --config $CFG
       $PY observational/run_check_eq4.py --config $CFG; }
D5() { say D5 "figure: one mixed-sky realization with FG radii (copy of the old figure kept)"
       local f
       for f in $RES/discs_fiducial_H1_H2_H3/Maps_*_n1.png $RES/discs_fiducial_H1_H2_H3/Maps_*_n1.pdf; do
           [ -f "$f" ] && cp "$f" "${f%.*}_r30.${f##*.}"
       done
       $PY scripts/plot_maps.py --config $DCFG $FG $B1 --nreal 1 --no_suptitle \
           --legend "R: Planck 2018" "H1" "H2" "H3"; }

# ----------------------------------------------------------------------------- P
P1() { say P1 "OPTIONAL paper 1: k does not depend on the seam or on the band width"
       $PY scripts/run_prediction.py --config $CFG --scan --covariance gaussian --blend 1
       $PY scripts/run_prediction.py --config $CFG --scan --covariance gaussian --naive_mask_h 10; }

# ----------------------------------------------------------------------------- driver
ALL_A="A1 A2 A3 A4 A5"; ALL_B="B1 B2 B3 B4"; ALL_C="C1 C2 C3 C4"; ALL_D="D1 D2 D3 D5"
if [ $# -eq 0 ] || [ "$1" = "list" ]; then
    grep -E '^[A-Z][0-9]\(\) \{ say' "$0" | sed -E 's/\(\) \{ say [A-Z][0-9] "/: /; s/"$//'
    exit 0
fi
for arg in "$@"; do
    case $arg in
        A) steps=$ALL_A ;; B) steps=$ALL_B ;; C) steps=$ALL_C ;; D) steps=$ALL_D ;;
        *) steps=$arg ;;
    esac
    for s in $steps; do "$s"; done
done
