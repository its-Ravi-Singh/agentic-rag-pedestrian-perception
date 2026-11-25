import argparse

import pandas as pd

# puts two agent_test.csv side by side, eg old code vs new code
# all adapters, rule and oracle should match, else the runs are not comparable

COLS = ["method", "adapters", "ms", "esc_rate", "mean_acc", "look_acc", "cross_acc", "look_f1", "cross_f1"]
SAME = ["all adapters", "rule based", "oracle"]


def best_agent(df):
    # the most complete agent row in that file
    for name in ["agent (all steps)", "router + gate", "router"]:
        if name in df.method.values:
            return df[df.method == name].iloc[0]
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    old = pd.read_csv(args.old)[COLS]
    new = pd.read_csv(args.new)[COLS]
    old.insert(0, "code", "old")
    new.insert(0, "code", "new")
    df = pd.concat([old, new], ignore_index=True)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    for name in SAME:
        a = old[old.method == name]
        b = new[new.method == name]
        if len(a) and len(b) and abs(a.mean_acc.iloc[0] - b.mean_acc.iloc[0]) > 1e-6:
            print("note:", name, "is different in the two runs, fine if the adapters changed, otherwise check the cache")

    a, b = best_agent(old), best_agent(new)
    if a is not None and b is not None:
        print(f"\nbest old ({a.method}) vs best new ({b.method}), new minus old:")
        for c in COLS[1:]:
            print(f"   {c:10s} {a[c]:8.3f} -> {b[c]:8.3f}   ({b[c] - a[c]:+.3f})")

    if args.out:
        df.to_csv(args.out, index=False)
        print("saved", args.out)
