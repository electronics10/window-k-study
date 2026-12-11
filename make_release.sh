#!/usr/bin/env bash
# make_release.sh -- build the download package for readers who do not use git:
#   dist/window-k-report/      REPORT.md, REPORT.zh-TW.md, REPORT.pdf, REPORT.zh-TW.pdf,
#                              results/*.png (only the figures the reports use), README.txt
#   dist/window-k-report.zip   the same folder, zipped
# Needs pixi (pandoc and typst are fetched into a temporary environment by `pixi exec`)
# and the Noto Sans / Noto Sans CJK TC fonts (installed system-wide on this machine).
set -euo pipefail
cd "$(dirname "$0")"
D=dist/window-k-report
rm -rf dist
mkdir -p "$D/results"
cp REPORT.md REPORT.zh-TW.md "$D/"
grep -oh "results/[A-Za-z0-9_]*\.png" REPORT.md REPORT.zh-TW.md | sort -u | xargs -I{} cp {} "$D/results/"

# Typst rules: smaller, unjustified text in tables; figures with no caption gap.
cat > dist/typst-rules.typ <<'EOF'
#show table: set text(size: 8pt)
#show table: set par(justify: false)
#show table.cell.where(y: 0): set text(weight: "bold")
#set table(inset: (x: 4pt, y: 3pt))
#show figure: set block(breakable: true)
EOF

build() {  # $1 = markdown file, $2 = main font, $3 = language
  local md=$1 font=$2 lang=$3 base=${1%.md}
  printf 'papersize: a4\nfontsize: 10pt\nmainfont: "%s"\nlang: %s\nmargin:\n  x: 1.8cm\n  y: 2cm\n' \
    "$font" "$lang" > dist/meta.yaml
  pixi exec -s pandoc -s typst -- bash -c "
    cd $D &&
    pandoc $md -f gfm -t typst --standalone --metadata-file ../meta.yaml \
      --include-before-body ../typst-rules.typ -o $base.typ"
  # wide tables: give the label column more room than the number columns
  python3 - "$D/$base.typ" <<'EOF'
import re, sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
def cols(m):
    n = int(m.group(1))
    return f"columns: (1.8fr,) + (1fr,) * {n - 1}," if n >= 5 else m.group(0)
s = re.sub(r"columns: (\d+),", cols, s)
open(p, "w", encoding="utf-8").write(s)
EOF
  pixi exec -s typst -- bash -c "cd $D && typst compile --font-path /usr/share/fonts $base.typ $base.pdf" \
    2>&1 | grep -v "unknown font family" || true
  rm -f "$D/$base.typ"
}
build REPORT.md "Noto Sans" en
build REPORT.zh-TW.md "Noto Sans CJK TC" zh

cat > "$D/README.txt" <<'EOF'
Window-k study: does a scatter-predicting neural network do better when it sees more
neighbouring slices?

Open REPORT.pdf (English) or REPORT.zh-TW.pdf (Traditional Chinese / 繁體中文).
The .md files are the same reports as plain text (Markdown); the figures they show are in
the results/ folder. Keep the folder together if you open the .md files.
EOF
rm -f dist/meta.yaml dist/typst-rules.typ
(cd dist && zip -qr window-k-report.zip window-k-report)
ls -la dist "$D"
