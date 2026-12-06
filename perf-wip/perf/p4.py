from w1 import *
from w2 import bridges
from prof import prof
import sys
rbd = pairs_rbd(); nr = bridges()
args = rbd._init_args; nargs = nr._init_args
if sys.argv[1] == "r":
    prof(lambda: [type(rbd)(**args) for _ in range(50)], 70, sys.argv[2])
else:
    prof(lambda: [type(nr)(**nargs) for _ in range(50)], 60, sys.argv[2])
