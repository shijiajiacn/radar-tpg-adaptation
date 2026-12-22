"""Bundle results for return: results/, CHANGES.md and per-run result.json / run.log / predictions.
Excludes checkpoints (best.pt) and the downloaded Pantomime raw data."""
import os, zipfile

KEEP = {"result.json", "run.log", "run.json", "test_predictions.npz", "adapt_predictions.npz"}
with zipfile.ZipFile("results_package.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for dp, _, fs in os.walk("results"):
        for f in fs:
            z.write(os.path.join(dp, f))
    for dp, _, fs in os.walk("runs"):
        for f in fs:
            if f in KEEP:
                z.write(os.path.join(dp, f))
    if os.path.exists("CHANGES.md"):
        z.write("CHANGES.md")
print("wrote results_package.zip", os.path.getsize("results_package.zip") // 1024, "KB")
