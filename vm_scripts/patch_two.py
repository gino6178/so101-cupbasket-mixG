# patch_two.py <oracle path>: opt-in V4_TWO_ONLY=1 -> continuous runs (no V4_EP_LIST) only issue layouts that need both arms
import sys
p = sys.argv[1]; s = open(p).read()
old = """            idx = self.ep_list[self.next_idx] if self.ep_list is not None else self.next_idx
            self.next_idx += 1
            lays.append((r, idx, make_layout(self.seed, idx, self.rack)))"""
new = """            while True:  # nvcomp 11/27: V4_TWO_ONLY=1 skips layouts whose vessels are all on one side (one arm only)
                idx = self.ep_list[self.next_idx] if self.ep_list is not None else self.next_idx
                self.next_idx += 1
                lay = make_layout(self.seed, idx, self.rack)
                if os.environ.get("V4_TWO_ONLY", "0") != "1" or self.ep_list is not None:
                    break
                mid = 0.5 * (lay.pan[0][0] + lay.pan[1][0])
                if len({lay.start[i][0] < mid for i, _ in lay.pairs}) == 2:
                    break
            lays.append((r, idx, lay))"""
if new in s: print("already"); sys.exit()
assert s.count(old) == 1, "anchor not found"
open(p, "w").write(s.replace(old, new)); print("patched")
