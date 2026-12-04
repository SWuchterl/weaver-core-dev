#!/bin/bash
# Copy a plot folder tree (png, pdf, csv, txt) to the EOS web area (php-plots browser):  deploy_www.sh <plot folder> <name>
WWW=${WWW:-/eos/user/s/sewuchte/www/LeptonID/ParT2024_electron/v5aux3_full1}
mkdir -p "$WWW/$2" && (cd "$1" && find . \( -name "*.png" -o -name "*.pdf" -o -name "*.csv" -o -name "*.txt" \) | cpio -pdm "$WWW/$2" 2>/dev/null)
echo "$(find "$WWW/$2" -type f | wc -l) files in $WWW/$2"
