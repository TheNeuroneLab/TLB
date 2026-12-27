#!/bin/bash
# full reproduction, about 20-30 minutes on 8 cores. French-library zips are fetched by get_french.sh, all other prices by the data scripts
cd "$(dirname "$0")" && mkdir -p ../data ../results ../output
P=${PYTHON:-python}
./get_french.sh || exit 1
$P 00_data.py
for f in 01 23 45; do $P 01_size.py $f 3 & done; wait
$P -c "import pandas as pd,glob; pd.concat([pd.read_csv(f) for f in sorted(glob.glob('../results/size_??.csv'))]).to_csv('../results/size_all.csv',index=False)"
$P 02_compare.py 0 & $P 02_compare.py 1 & wait
$P 03_twoparam.py
$P 04_real.py industry & $P 04_real.py sizebm & (for u in fx commodity index crypto; do $P 04_real.py $u; done) & wait
$P 05_real_summary.py > ../results/real_summary.txt
for p in tail sizing design ledger; do $P 06_theory.py $p & done; wait
$P 13_holdout_data.py; $P 11_bias.py; for f in 0 1; do $P 12_rivals.py $f; done
$P 13_holdout.py intl main 48 5 125 1260 1000 1 4 & $P 13_holdout.py stocks main 48 5 125 1260 1000 1 4 & wait
for u in industry sizebm index fx commodity crypto; do $P 13_holdout.py $u main 48 5 125 1260 300 1 8; done
for a in "w630 48 5 60 630" "w2520 48 5 250 2520" "short 48 2 60 1260" "long 48 20 250 1260" "m24 24 5 125 1260" "m96 96 5 125 1260"; do $P 13_holdout.py industry $a 200 1 8; done
$P 13_holdout.py industry noscale 48 5 125 1260 200 0 8
for k in 0 1 2 3; do $P 14_searches.py $k & done; wait; $P 15_independent.py; $P 16_oos.py; $P 17_cauchy.py
$P 07_pricelist.py; $P 08_walkcheck.py; $P 09_paperdata.py; $P 19_figdata3.py
$P 20_round3.py & $P 25_figdata4.py & wait; $P 21_nested.py
for k in 0 2 3 4; do $P 22_corrected.py $k 2 & done; wait
($P 23_market3.py industry 2; $P 23_market3.py index 2; $P 23_market3.py fx 2) & ($P 23_market3.py sizebm 2; $P 23_market3.py crypto 2; $P 23_market3.py commodity 2) & ($P 23_market3.py intl 2; $P 23_market3.py stocks 2) & ($P 24_length.py 0 2; $P 24_length.py 1 2) & wait
# round 4
$P 30_screen.py; for a in dir look "pop 0" "pop 1"; do $P 31_rules.py $a; done; $P 32_era.py
for k in smooth binary; do $P 33_gaming.py $k; $P 37_corrected.py $k; $P 38_decision.py $k; done
$P 34_tradable_data.py; for u in industry sizebm index fx commodity crypto intl stocks etf futures; do $P 35_stale.py $u; done; $P 36_stale_summary.py
$P 39_dsr.py 0; $P 39_dsr.py 1; $P 40_agree.py
for u in industry index etf; do $P 41_newrules_market.py $u; $P 41_newrules_market.py $u x; done; $P 42_figdata.py
$P 10_exhibits.py
