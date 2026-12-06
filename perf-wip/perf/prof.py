import cProfile, pstats, sys, io, warnings
warnings.simplefilter("ignore")
def prof(f, n=25, sort="cumulative"):
    pr = cProfile.Profile(); pr.enable(); r = f(); pr.disable()
    s = io.StringIO(); ps = pstats.Stats(pr, stream=s); ps.sort_stats(sort).print_stats(n)
    out = s.getvalue()
    import re
    out = out.replace("/home/user/wt-perf-bench/repyability/", "").replace("/home/user/venv-perf/lib/python3.11/site-packages/", "")
    print(out[out.find("ncalls")-80:])
    return r
