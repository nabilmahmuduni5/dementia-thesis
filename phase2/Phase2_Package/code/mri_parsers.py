"""Parsers that turn FreeSurfer / FastSurfer / SynthSeg outputs into one row of region volumes."""
import glob, os, re
import numpy as np
import pandas as pd

SKIP_STRUCTS = re.compile(r"(unknown|corpuscallosum|cc_|wm-hypo|non-wm|optic|vessel|choroid|csf$|5th|4th|3rd|"
                          r"inf-lat|brain-stem|cerebellum|ventraldc|^wm-|undetermined)", re.I)


def parse_stats_file(path):
    """Parse a FreeSurfer-format .stats file (aseg.stats, aseg+DKT.stats, lh.aparc.stats ...).
    Returns (volumes: dict name->mm3, measures: dict like {'eTIV': ..., 'BrainSegVolNotVent': ...})."""
    vols, meas, cols = {}, {}, None
    hemi = ""
    base = os.path.basename(path)
    if base.startswith(("lh.", "rh.")):
        hemi = base[:2]
    with open(path) as f:
        for line in f:
            if line.startswith("# Measure"):
                parts = [p.strip() for p in line[len("# Measure"):].split(",")]
                if len(parts) >= 4:
                    try: meas[parts[1]] = float(parts[3])
                    except ValueError: pass
            elif line.startswith("# ColHeaders"):
                cols = line.split()[2:]
            elif not line.startswith("#") and line.strip() and cols:
                v = line.split()
                row = dict(zip(cols, v))
                name = row.get("StructName")
                if name is None:
                    continue
                if "Volume_mm3" in row:
                    vols[name] = float(row["Volume_mm3"])
                elif "GrayVol" in row:
                    vols[f"ctx-{hemi}-{name}"] = float(row["GrayVol"])
    return vols, meas


def fastsurfer_subject_row(subject_dir):
    """Collect volumes for one FastSurfer/FreeSurfer subject folder (uses stats/*.stats)."""
    row, meas = {}, {}
    for p in sorted(glob.glob(os.path.join(subject_dir, "stats", "*.stats"))):
        b = os.path.basename(p)
        if b.startswith(("aseg", "aparc+aseg")) or b.startswith(("lh.aparc.stats", "rh.aparc.stats",
                                                                   "lh.aparc.DKTatlas", "rh.aparc.DKTatlas")):
            v, m = parse_stats_file(p)
            for k, val in v.items():
                row.setdefault(k, val)
            meas.update(m)
    row = {k: v for k, v in row.items() if not SKIP_STRUCTS.search(k.replace("Left-", "").replace("Right-", "").lower())}
    icv = meas.get("eTIV") or meas.get("EstimatedTotalIntraCranialVol") or meas.get("MaskVol")
    row["icv"] = icv if icv else np.nan
    return row


def synthseg_table(csv_path):
    """SynthSeg --vol CSV  ->  DataFrame indexed by scan name, with 'icv' column."""
    df = pd.read_csv(csv_path)
    df = df.rename(columns={df.columns[0]: "scan"}).set_index("scan")
    icv_col = [c for c in df.columns if "intracranial" in c.lower()]
    if icv_col:
        df = df.rename(columns={icv_col[0]: "icv"})
    keep = [c for c in df.columns if c == "icv" or not SKIP_STRUCTS.search(c.replace(" ", "").lower())]
    return df[keep]


def canonical_region_name(name):
    """Make names from different tools comparable:
    'Left-Hippocampus' / 'left hippocampus' -> 'left_hippocampus' ;
    'ctx-lh-superiorfrontal' / 'lh_superiorfrontal_volume' -> 'ctx_lh_superiorfrontal'."""
    n = name.strip().lower().replace(" ", "-").replace("_", "-")
    n = re.sub(r"-(volume|grayvol)$", "", n)
    m = re.match(r"(ctx-)?(lh|rh)-([a-z]+)$", n)
    if m:
        return f"ctx_{m.group(2)}_{m.group(3)}"
    n = n.replace("left-", "left_").replace("right-", "right_")
    return re.sub(r"[^a-z_]", "", n.replace("-", "_"))
