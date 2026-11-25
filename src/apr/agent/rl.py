import numpy as np
import torch

from apr.agent.features import items_of, state_feats
from apr.data.cache import ALL
from apr.perception.calibration import scale


def frame_cost(frames):
    # avg ms of running everything on a frame, used to scale the time penalty
    tot = []
    for f in frames:
        c = 0.0
        for n in ALL:
            c += f["ms"][n] * len(items_of(f, n))
        tot.append(c)
    return float(np.mean(tot))


def split_videos(frames):
    vids = {}
    for f in frames:
        vids.setdefault(f["video"], []).append(f)
    return list(vids.values())


def rollout(model, frames, temps, lam, norm, greedy=False):
    state = {"mem": {}, "last": {}, "first": True}
    logps, rewards = [], []
    for f in frames:
        probs = {}
        for n in ALL:
            t = temps.get(n, 1.0)
            p = f["probs"][n]
            probs[n] = scale(p, t) if t != 1.0 and len(p) else p
        feats = state_feats(f, state)
        x = torch.from_numpy(np.concatenate([f["cls"], feats]))[None]
        p_run = torch.sigmoid(model(x))[0]
        if greedy:
            act = (p_run > 0.5).float()
        else:
            # sample run/skip for each adapter
            act = torch.bernoulli(p_run.detach())
        logps.append(act * torch.log(p_run + 1e-6) + (1 - act) * torch.log(1 - p_run + 1e-6))

        r = []
        for i, n in enumerate(ALL):
            items = items_of(f, n)
            out = probs[n].copy()
            fresh = np.zeros(len(items), dtype=bool)
            for j, tr in enumerate(items):
                key = (tr, n)
                if act[i] > 0 or key not in state["mem"]:
                    fresh[j] = True
                else:
                    out[j] = state["mem"][key]
            if len(items):
                agree = float((out.argmax(axis=1) == probs[n].argmax(axis=1)).mean())
            else:
                agree = 1.0
            cost = f["ms"][n] * fresh.sum() / norm
            # reward = same answer as full model minus time
            r.append(agree - lam * cost)
            for j, tr in enumerate(items):
                state["mem"][(tr, n)] = out[j]
                if fresh[j]:
                    state["last"][(tr, n)] = f["frame"]
        rewards.append(r)
        state["first"] = False
    return torch.stack(logps), np.array(rewards, dtype=np.float32)


def returns(rewards, gamma):
    g = np.zeros_like(rewards)
    run = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        run = rewards[t] + gamma * run
        g[t] = run
    return g


def train_rl(model, frames, temps, lam, epochs=20, lr=1e-4, gamma=0.9, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    norm = frame_cost(frames) / len(ALL)
    videos = split_videos(frames)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(videos))
        total = 0.0
        for v in order:
            logps, rew = rollout(model, videos[v], temps, lam, norm)
            g = returns(rew, gamma)
            # normalise returns so lambda does not blow up the grads
            adv = (g - g.mean(axis=0)) / (g.std(axis=0) + 1e-6)
            loss = -(logps * torch.from_numpy(adv)).sum() / len(videos[v])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(rew.sum())
        hist.append(total / len(frames))
        print(f"   lam {lam} epoch {ep + 1}: mean reward per frame {hist[-1]:.3f}")
    model.eval()
    return model, hist
