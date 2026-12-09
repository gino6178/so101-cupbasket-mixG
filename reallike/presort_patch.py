"""presort_patch.py <sim/mj/run.py>: MJ_PRESORT_P=p -> every vessel that is NOT commanded starts inside a random basket
(its type's zone, stacked on same-type vessels already there) with probability p, as in the real cell where baskets are
often occupied before the instruction. Unset / 0 = unchanged, same RNG stream. Idempotent; original -> .bak_presort."""
import py_compile, shutil, sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "nvcomp-presort" in s:
    print("ALREADY"); sys.exit(0)
shutil.copy(p, p + ".bak_presort")
a = 'SCATTER = os.environ.get("MJ_SCATTER", "0") == "1"  # nvcomp-scatter'
assert s.count(a) == 1
s = s.replace(a, a + '\nPRESORT_P = float(os.environ.get("MJ_PRESORT_P", "0"))  # nvcomp-presort (12/7): non-commanded vessels start in baskets')
b = '''            ok = False
            for _ in range(3000):
                x = rng.uniform(self.pan[0][0] + 0.105 + g["r_top"], self.pan[1][0] - 0.105 - g["r_top"])'''
assert s.count(b) == 1
s = s.replace(b, '''            ok = False
            pre_ = (i not in cmd) and PRESORT_P > 0 and not self.rack and bool(rng.random() < PRESORT_P)  # nvcomp-presort
            for _ in range(0 if pre_ else 3000):
                x = rng.uniform(self.pan[0][0] + 0.105 + g["r_top"], self.pan[1][0] - 0.105 - g["r_top"])''')
open(p, "w", encoding="utf-8", newline=chr(10)).write(s)
py_compile.compile(p, doraise=True)
print("PATCHED_PRESORT")
