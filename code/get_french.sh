#!/bin/bash
# Daily portfolio files of the Kenneth R. French Data Library -> ../data/ff (existing files are kept)
cd "$(dirname "$0")" && mkdir -p ../data/ff
U=https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp
for f in F-F_Research_Data_Factors_daily 49_Industry_Portfolios_daily 100_Portfolios_10x10_Daily \
         {Europe,Japan,Asia_Pacific_ex_Japan,North_America}_25_Portfolios_ME_BE-ME_daily; do
  z=../data/ff/${f}_CSV.zip
  [ -s "$z" ] || curl -fsSL --retry 3 -o "$z" "$U/${f}_CSV.zip" || { echo "download failed: $f"; rm -f "$z"; exit 1; }
done
