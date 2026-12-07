"""realexpo_patch.py <bimanual/wx_real.py>: WX_EXPO=lo,hi = exposure range of the image aug (TopAug, wide lighting);
default 0.5,1.8 (unchanged). Idempotent; original kept as .bak_realexpo. 12/6: the real views are ~1.2x brighter."""
import shutil, sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
if "nvcomp-realexpo" in s:
    print("already patched"); raise SystemExit
old = "self.expo[ids] = torch.exp(c * _u((k, 1), math.log(0.5), math.log(1.8), d))"
assert s.count(old) == 1
shutil.copyfile(p, p + ".bak_realexpo")
new = ('_e = [float(_v) for _v in os.environ.get("WX_EXPO", "0.5,1.8").split(",")]  # nvcomp-realexpo\n'
       '            self.expo[ids] = torch.exp(c * _u((k, 1), math.log(_e[0]), math.log(_e[1]), d))')
if "\r\n" in s: new = new.replace("\n", "\r\n")
open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new)); print("REALEXPO_PATCH_OK")
