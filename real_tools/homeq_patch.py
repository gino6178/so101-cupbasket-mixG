"""homeq_patch.py <bimanual/oracle_cup_basket_v4.py>: V4_HOME_Q="l0/l1/l2/l3/l4[/grip],r0/.../r4[/grip]" = reset pose per
arm (Isaac / real convention, rad). Idempotent, inert when unset; original -> .bak_homeq."""
import shutil, sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
if "nvcomp-homeq" in s:
    print("already patched"); raise SystemExit
old = '                pos[:, 0] = float(os.environ["V4_HOME_PAN"].split(",")[a])'
assert s.count(old) == 1
new = old + '''
            if os.environ.get("V4_HOME_Q"):  # nvcomp-homeq
                _q = [float(_v) for _v in os.environ["V4_HOME_Q"].split(",")[a].split("/")]
                pos[:, :len(_q)] = torch.tensor(_q, device=dev, dtype=pos.dtype)'''
if "\r\n" in s: new = new.replace("\n", "\r\n")
shutil.copyfile(p, p + ".bak_homeq"); open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new)); print("HOMEQ_PATCH_OK")
