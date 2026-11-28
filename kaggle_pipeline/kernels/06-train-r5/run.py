import glob, os, sys
code = os.path.dirname(glob.glob("/kaggle/input/**/frame_prep.py", recursive=True)[0])
sys.path.insert(0, code)
import train_crowd
train_crowd.main(**{'init': 'v3', 'lr_layer4': 3e-05, 'lr_fc': 0.0003, 'run_id': 'R5'})
