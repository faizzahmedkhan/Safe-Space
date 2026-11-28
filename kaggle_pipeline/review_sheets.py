"""Contact sheets for a manual label review of a manifest subset.
  python review_sheets.py <name> <source> <label> <bins>"""
import csv, os, sys, zipfile
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
name, source, label, bins = sys.argv[1:5]
rows = [r for r in csv.DictReader(open(f"{HERE}/out/manifest_final.csv"))
        if r["source_dataset"] == source and r["label"] == label and r["density_bin"] in bins and r["split"] != "drop"]
z = zipfile.ZipFile(f"{HERE}/out/index/thumbs.zip")
print(len(rows), "clips")
for p in range(0, len(rows), 30):
    tiles = []
    for r in rows[p:p + 30]:
        img = cv2.resize(cv2.imdecode(np.frombuffer(z.read(r["clip_id"] + ".jpg"), np.uint8), 1), (256, 150))
        cv2.rectangle(img, (0, 0), (256, 14), (0, 0, 0), -1)
        cv2.putText(img, r["clip_id"], (2, 11), 0, 0.38, (255, 255, 255), 1)
        tiles.append(img)
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(f"{HERE}/out/sheets/{name}_{p // 30:02d}.jpg",
                np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
    print(f"{name}_{p // 30:02d}.jpg")
