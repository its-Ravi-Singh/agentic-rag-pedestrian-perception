from apr.agent.controller import GATED

# turns one decision log entry into a short readable line
# names = {adapter: {class id: label}} from adapter_info


def explain(e, names):
    s = f"video {e['video']} frame {e['frame']}: "
    s += "ran " + (", ".join(e["initial"]) if e["initial"] else "nothing new")
    if e["escalated"]:
        s += f". unsure ({e['reason']}) so: " + "; ".join(e["actions"] or ["nothing left to run"])
    for i, t in enumerate(e["tracks"]):
        labels = [names[n][e["pred"][n][i]] for n in GATED]
        s += f". ped {t}: " + ", ".join(labels)
    s += f". {e['ms']} ms"
    return s
