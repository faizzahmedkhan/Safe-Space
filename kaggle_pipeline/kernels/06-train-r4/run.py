import glob, os, sys
code = os.path.dirname(glob.glob("/kaggle/input/**/frame_prep.py", recursive=True)[0])
sys.path.insert(0, code)
import train_crowd
train_crowd.main(**{'init': 'v3', 'cell_boost': {'normal/C': 2.0}, 'run_id': 'R4'})
