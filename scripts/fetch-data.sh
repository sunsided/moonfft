#!/usr/bin/env bash
# Downloads the LOLA height map and the reference spherical-harmonic model into data/.
# Files already present with the expected size are skipped.
set -euo pipefail

PDS="https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img"
ZENODO="https://zenodo.org/api/records/10820774/files"
DATA="$(dirname "$0")/../data"
mkdir -p "$DATA"

# fetch <url> <file> <expected size in bytes> [md5]
fetch() {
    local url=$1 out="$DATA/$2" size=$3 md5=${4:-}
    if [[ -f $out && $(stat -c %s "$out") == "$size" ]]; then
        echo "ok    $2"
        return
    fi
    echo "fetch $2"
    curl -fL --retry 3 -o "$out.part" "$url"
    [[ $(stat -c %s "$out.part") == "$size" ]] || { echo "size mismatch: $2" >&2; exit 1; }
    if [[ -n $md5 ]]; then
        echo "$md5  $out.part" | md5sum -c --quiet - || { echo "md5 mismatch: $2" >&2; exit 1; }
    fi
    mv "$out.part" "$out"
}

fetch "$PDS/ldem_16.lbl" ldem_16.lbl 5121
fetch "$PDS/ldem_16.img" ldem_16.img 33177600
fetch "$ZENODO/Moon_LOLA_shape_719.bshc.gz/content" Moon_LOLA_shape_719.bshc.gz 3981662 2a95a74207d4e9d4b330ac973ca459ee
fetch "$ZENODO/Moon_LOLA_shape_1439.bshc.gz/content" Moon_LOLA_shape_1439.bshc.gz 15896387 5f0b147f28e9b443a242267268e0525c
