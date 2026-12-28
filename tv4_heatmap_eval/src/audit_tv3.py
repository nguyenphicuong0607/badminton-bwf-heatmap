import pandas as pd
from config import MATCHES, TV3_OUTPUTS_DIR, TV4_OUTPUTS_DIR

rows = []
for match in MATCHES:
    csv_path = TV3_OUTPUTS_DIR / match / "trajectory_tv3_clean.csv"
    df = pd.read_csv(csv_path)
    valid = df[df["is_valid"] == 1]
    reasons = df["reason"].value_counts(normalize=True).to_dict() if "reason" in df.columns else {}
    rows.append({
        "match": match,
        "total_rows": len(df),
        "valid_rows": len(valid),
        "valid_pct": round(len(valid) / max(len(df), 1) * 100, 2),
        "x_min": round(valid["X_m"].min(), 3) if len(valid) else None,
        "x_max": round(valid["X_m"].max(), 3) if len(valid) else None,
        "y_min": round(valid["Y_m"].min(), 3) if len(valid) else None,
        "y_max": round(valid["Y_m"].max(), 3) if len(valid) else None,
        "ok_pct": round(reasons.get("ok", 0) * 100, 2),
        "jump_fix_pct": round(reasons.get("jump_fix", 0) * 100, 2),
        "interp_pct": round(reasons.get("interpolated", 0) * 100, 2),
    })

out = pd.DataFrame(rows)
TV4_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
out_path = TV4_OUTPUTS_DIR / "audit_tv3.csv"
out.to_csv(out_path, index=False)
print(out.to_string(index=False))