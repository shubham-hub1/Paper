"""Combine the beta-sweep fidelity runs (beta_fid/b<beta>_<video>/metrics.csv) into one CSV."""
import csv
import glob
import os
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "beta_fidelity.csv"
rows = []
for f in sorted(glob.glob(os.path.join("beta_fid", "b*_*", "metrics.csv"))):
    video = os.path.basename(os.path.dirname(f)).split("_", 1)[1]
    for r in csv.DictReader(open(f)):
        r["video"] = video
        rows.append(r)
if not rows:
    sys.exit("no beta_fid results found")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["video"] + [k for k in rows[0] if k != "video"])
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out} ({len(rows)} rows)")
