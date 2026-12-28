from pathlib import Path

TV4_ROOT = Path(__file__).resolve().parent
TV3_OUTPUTS_DIR = TV4_ROOT.parent / "pipeline_TV1_to_TV3" / "outputs"
TV4_OUTPUTS_DIR = TV4_ROOT / "outputs"

if TV3_OUTPUTS_DIR.exists():
    MATCHES = sorted([
        p.name for p in TV3_OUTPUTS_DIR.iterdir()
        if p.is_dir() and (p / "trajectory_tv3_clean.csv").exists()
    ])
else:
    MATCHES = [
        "match2_asia2019",
        "match3_sen",
        "match4_friend",
        "match5_friend",
    ]

VIDEOS = {m: None for m in MATCHES}
