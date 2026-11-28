"""Local sanity check of ingest + prep on the few videos in data/ (no Kaggle)."""
import glob, os, sys, zipfile, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "lib"), os.path.dirname(HERE)]
import ingest, prep

if __name__ == "__main__":
    ingest.WORK = tempfile.mkdtemp()
    vids = sorted(glob.glob(os.path.join(HERE, "..", "data", "*", "*.mp4")))[:3]
    tasks = [dict(source="LOCAL", path=p, label="normal", orig_label="x", video_id=os.path.basename(p),
                  scene_id=os.path.basename(p), max_clips=2) for p in vids]
    r = ingest.run("local", tasks, workers=2)
    assert r["total_clips"] > 0
    assert ingest.plan_windows(1.0, 3) == []
    assert ingest.plan_windows(60, 4, [(30, 31.5)]) == [(450, 22)]
    print(ingest.plan_windows(1.2, 3), ingest.plan_windows(20, 2), ingest.plan_windows(60, 4, [(30, 31.5)]),
          ingest.plan_windows(60, 4, [(10, 20)]))
    d = ingest.WORK + "/x"
    zipfile.ZipFile(ingest.WORK + "/clips_local.zip").extractall(d)
    a = prep.prep_clip(sorted(glob.glob(d + "/*.mp4"))[0])
    print("prep", a.shape, a.dtype)
    print("SMOKE OK")
