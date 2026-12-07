"""tr_patch.py <openpi root>: scripts/train.py - with NV_TOP_RES the startup image log (which concatenates the three
camera images) is replaced by PNGs of the first samples' top image in $NV_IMG_DUMP (default ~/hib). Idempotent."""
import sys
p = sys.argv[1] + "/scripts/train.py"
s = open(p, encoding="utf-8").read()
if "nvcomp-hires" in s:
    print("already patched"); raise SystemExit
open(p + ".bak_hires", "w", encoding="utf-8").write(s)
i = s.index("    images_to_log = [")
j = s.index("\n", s.index("wandb.log({\"camera_views\"", i)) + 1
blk = s[i:j]
new = ('    if os.environ.get("NV_TOP_RES"):  # nvcomp-hires: image sizes differ per camera\n'
       '        from PIL import Image as _Im\n'
       '        _d = os.environ.get("NV_IMG_DUMP", os.path.expanduser("~/hib")); os.makedirs(_d, exist_ok=True)\n'
       '        for _k, _v in batch[0].images.items():\n'
       '            for _i in range(min(8, len(_v))):\n'
       '                _Im.fromarray(np.asarray((np.array(_v[_i], np.float32) + 1) * 127.5).clip(0, 255).astype(np.uint8)).save(f"{_d}/{_k}_{_i}.png")\n'
       '    else:\n' + "".join("    " + l + "\n" for l in blk.rstrip("\n").split("\n")))
s = s[:i] + new + s[j:]
if "\nimport os\n" not in s:
    s = s.replace("\nimport ", "\nimport os\nimport ", 1)
open(p, "w", encoding="utf-8").write(s)
print("TR_PATCH_OK"); print(new)
