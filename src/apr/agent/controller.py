import numpy as np

from apr.agent.features import items_of, state_feats
from apr.data.cache import ALL, PB
from apr.perception.calibration import scale

# safety critical ones, we check confidence on these
GATED = ["look", "cross"]


class Agent:
    # runs a policy over cached frames
    # skipped adapter = reuse the last prediction for that ped (or scene)
    # tau = confidence gate, esc_k = extra adapters on escalation,
    # alpha = how much of last frame's belief to mix in when still unsure

    def __init__(self, policy, temps=None, tau=None, esc_k=2, alpha=0.0, cls_ms=0.0):
        self.policy = policy
        self.temps = temps or {}
        self.tau = tau
        self.esc_k = esc_k
        self.alpha = alpha
        self.cls_ms = cls_ms

    def cal(self, n, p):
        t = self.temps.get(n, 1.0)
        if t == 1.0 or len(p) == 0:
            return p
        return scale(p, t)

    def step(self, f, state, probs, n, run):
        # returns predictions for this adapter and which items were really computed
        items = items_of(f, n)
        out = probs[n].copy()
        fresh = np.zeros(len(items), dtype=bool)
        for i, t in enumerate(items):
            key = (t, n)
            if run or key not in state["mem"]:
                fresh[i] = True  # new ped has no old value so we have to run it
            else:
                out[i] = state["mem"][key]
        return out, fresh

    def escalate(self, f, state, probs, done, fired, scores):
        unsure, reason, actions, ms = False, "", [], 0.0
        is_ped = f.get("is_ped")
        if is_ped is None:
            is_ped = np.ones(len(f["tracks"]), dtype=bool)
        unsure_peds = np.zeros(len(f["tracks"]), dtype=bool)
        for n in GATED:
            out, fresh = done[n]
            if len(out) == 0:
                continue
            low = (out.max(axis=1) < self.tau) & is_ped
            redo = low & ~fresh
            if redo.any():
                unsure = True
                unsure_peds = unsure_peds | redo
                reason += f"p({n})={out[redo].max(axis=1).min():.2f} < {self.tau} on old answer; "
                out[redo] = probs[n][redo]
                fresh = fresh | redo
                ms += f["ms"][n] * redo.sum()
                fired.add(n)
                actions.append(f"rerun {n} x{int(redo.sum())}")

            if self.alpha > 0:
                still = (out.max(axis=1) < self.tau) & is_ped
                mixed = 0
                for i, t in enumerate(items_of(f, n)):
                    # mem still holds last frame here, it is updated after this
                    if still[i] and (t, n) in state["mem"]:
                        out[i] = (1 - self.alpha) * out[i] + self.alpha * state["mem"][(t, n)]
                        mixed += 1
                if mixed:
                    unsure = True
                    actions.append(f"prior {n} x{mixed}")
            done[n] = [out, fresh]

        if unsure_peds.any() and self.esc_k > 0:
            others = [n for n in PB if n not in GATED]
            others = sorted(others, key=lambda a: -scores[a])[:self.esc_k]
            for n in others:
                out, fresh = done[n]
                redo = unsure_peds & ~fresh
                if redo.any():
                    out[redo] = probs[n][redo]
                    fresh = fresh | redo
                    ms += f["ms"][n] * redo.sum()
                    fired.add(n)
                    done[n] = [out, fresh]
                    actions.append(f"extra {n} x{int(redo.sum())}")
        return unsure, reason.strip().rstrip(";"), actions, ms

    def run(self, frames, keep_log=False, collect=False, expert=None, on_frame=None):
        # expert: if given, the router training labels come from it instead of
        # from the policy we are following (this is the dagger part)
        preds = {n: [] for n in ALL}
        ys = {n: [] for n in ALL}
        fired_n, ms_list, esc_n = [], [], 0
        log, X, Y = [], [], []
        state, video = None, None

        for f in frames:
            if f["video"] != video:
                state = {"mem": {}, "last": {}, "first": True}
                video = f["video"]

            probs = {n: self.cal(n, f["probs"][n]) for n in ALL}
            feats = state_feats(f, state)
            mask, scores = self.policy.decide(f, state, probs, feats)
            if collect:
                target = expert.decide(f, state, probs, feats)[0] if expert else mask
                X.append(np.concatenate([f["cls"], feats]))
                Y.append([float(target[n]) for n in ALL])

            total = self.cls_ms if getattr(self.policy, "needs_cls", False) else 0.0
            done = {}
            fired = set()
            for n in ALL:
                out, fresh = self.step(f, state, probs, n, mask[n])
                done[n] = [out, fresh]
                total += f["ms"][n] * fresh.sum()
                if fresh.any():
                    fired.add(n)
            first_mask = sorted(fired)

            esc, reason, actions = False, "", []
            if self.tau is not None and f["tracks"]:
                esc, reason, actions, extra = self.escalate(f, state, probs, done, fired, scores)
                total += extra
                esc_n += int(esc)

            for n in ALL:
                out, fresh = done[n]
                for i, t in enumerate(items_of(f, n)):
                    state["mem"][(t, n)] = out[i]
                    if fresh[i]:
                        state["last"][(t, n)] = f["frame"]
                preds[n].append(out.argmax(axis=1) if len(out) else np.zeros(0, dtype=int))
                ys[n].append(f["y"][n])
            state["first"] = False
            # lets the demo script see everything the agent did on this frame
            if on_frame is not None:
                on_frame(f, done, first_mask, sorted(fired), esc, reason, actions, total)

            fired_n.append(len(fired))
            ms_list.append(total)
            if keep_log:
                log.append({
                    "video": f["video"], "frame": f["frame"], "tracks": list(f["tracks"]),
                    "initial": first_mask, "escalated": esc, "reason": reason,
                    "actions": actions, "final": sorted(fired), "ms": round(float(total), 1),
                    "conf": {n: round(float(done[n][0].max(axis=1).min()), 3) for n in GATED if f["tracks"]},
                    "pred": {n: done[n][0].argmax(axis=1).tolist() for n in GATED},
                })

        res = {
            "preds": {n: np.concatenate(preds[n]) for n in ALL},
            "ys": {n: np.concatenate(ys[n]) for n in ALL},
            "adapters_per_frame": float(np.mean(fired_n)),
            "ms_per_frame": float(np.mean(ms_list)),
            "esc_rate": esc_n / max(len(frames), 1),
            "log": log,
        }
        if collect:
            res["X"] = np.array(X, dtype=np.float32)
            res["Y"] = np.array(Y, dtype=np.float32)
        return res
