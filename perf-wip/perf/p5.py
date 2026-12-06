import sys, warnings
warnings.simplefilter("ignore")
from prof import prof
from repyability.tests import catalogue, test_analysis_routes as checks
kind, method = sys.argv[1], sys.argv[2]
fam = sys.argv[5] if len(sys.argv) > 5 else "r"
kinds, calls = {"r": (catalogue.repairable_kinds, checks.REPAIRABLE_CALLS), "n": (catalogue.nonrepairable_kinds, checks.NONREPAIRABLE_CALLS)}[fam]
rbd = kinds()[kind]
prof(lambda: calls[method](rbd), int(sys.argv[3]) if len(sys.argv) > 3 else 35, sys.argv[4] if len(sys.argv) > 4 else "cumulative")
