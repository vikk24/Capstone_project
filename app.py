from pathlib import Path

out = Path("/mnt/data/app.py")
out.write_text(app_code, encoding="utf-8")
