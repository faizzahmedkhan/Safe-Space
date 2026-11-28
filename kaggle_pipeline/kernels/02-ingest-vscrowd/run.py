import glob, os, sys
code = os.path.dirname(glob.glob("/kaggle/input/**/frame_prep.py", recursive=True)[0])
sys.path.insert(0, code)
import sources
sources.run_group('vscrowd', limit=None)
