from w2 import *
from prof import prof
rbd = bridges()
print("=== tornado"); prof(lambda: rbd.tornado(500.0), 40)
print("=== joint"); prof(lambda: rbd.joint_importance(500.0), 25)
