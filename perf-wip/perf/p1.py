from w1 import *
from prof import prof
rbd = pairs_rbd()
print("== parameter_sensitivity"); prof(lambda: rbd.parameter_sensitivity(), 45)
print("== tottime"); rbd = pairs_rbd(); prof(lambda: rbd.parameter_sensitivity(), 25, "tottime")
