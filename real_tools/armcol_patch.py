"""armcol_patch.py <bimanual/wx_env.py>: WX_ARM_COLORS=r/g/b,r/g/b = fixed colour of the left / right arm (needs
WX_ARM_RAND=1). Idempotent, inert when unset; original -> .bak_armcol."""
import shutil, sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
if "nvcomp-armcol" in s:
    print("already patched"); raise SystemExit
old = "    col = torch.where(r < 0.3, black, torch.where(r < 0.6, white, color)).contiguous()"
assert s.count(old) == 1
new = old + '''
    if os.environ.get("WX_ARM_COLORS"):  # nvcomp-armcol
        _c = torch.tensor([[float(_v) for _v in _x.split("/")] for _x in os.environ["WX_ARM_COLORS"].split(",")], device=dev)
        col = _c.unsqueeze(1).expand(-1, k, -1).contiguous()'''
if "\r\n" in s: new = new.replace("\n", "\r\n")
shutil.copyfile(p, p + ".bak_armcol"); open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new)); print("ARMCOL_PATCH_OK")
