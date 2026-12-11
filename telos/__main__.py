"""Command line: python -m telos <command>.

  summary     the three regimes side by side
  teleology   how early a self-modifying history's ending can be read
  boxes       the three-box paradox under the ABL rule
  weak        weak values against a simulated pointer, and the no-signal check
  plot        write the figures to docs/
"""

import argparse
import json

import numpy as np

from . import capital, tsvf


def cmd_summary(args):
    rows = capital.summary(M=args.histories, seed=args.seed)
    print("%-11s %8s %10s %10s %14s" % ("regime", "reached", "share", "ceiling", "steps to cap"))
    for r in rows:
        print("%-11s %7.1f%% %10.3f %10.3f %14.0f" % (
            r["regime"], 100 * r["reached"], r["mean_final_share"], r["mean_final_ceiling"], r["median_steps_to_ceiling"]))


def cmd_teleology(args):
    p = capital.Params(capture=args.capture)
    h = capital.simulate("self_mod", M=args.histories, params=p, seed=args.seed)
    tel = capital.teleology(h, step=args.step)
    print("capture %.2f: %.1f%% of %d histories reach a machinic share of %.2f" % (
        args.capture, 100 * tel["reached"], args.histories, p.terminal))
    if tel["auc"] is None:
        return
    print("  t    gap    auc")
    for t, g, a in zip(tel["t"], tel["gap"], tel["auc"]):
        print("%4d %6.3f %6.3f" % (t, g, a))
    print("ending readable (auc >= 0.8) from step:", tel["readable_at"])
    print("interruptions in the first quarter: reached %.2f, missed %.2f" % (
        tel["early_cuts"]["reached"], tel["early_cuts"]["missed"]))
    if args.json:
        print(json.dumps(tel))


def cmd_boxes(args):
    for k, v in tsvf.three_box().items():
        print("%s: %.4f" % (k, v))


def cmd_weak(args):
    psi = tsvf.qubit(np.pi / 4)
    print("pre-selected along +45 degrees; post-selected eps radians away from orthogonal")
    print("%8s %12s %14s %14s" % ("eps", "weak value", "pointer / g", "P(post)"))
    for eps in (0.3, 0.1, 0.03, 0.01):
        phi = tsvf.qubit(-np.pi / 4 + eps)
        wv = tsvf.weak_value(tsvf.SZ, psi, phi).real
        p, m = tsvf.pointer(tsvf.SZ, psi, phi, g=args.g)
        print("%8.2f %12.2f %14.2f %14.2e" % (eps, wv, m / args.g, p))
    psi = tsvf.qubit(np.pi / 5)
    print("\nno-signal check, pre-selected at 36 degrees, <sz> = %.4f" % (psi.conj() @ tsvf.SZ @ psi).real)
    for b in (0.0, 0.7, 1.3):
        basis = [tsvf.qubit(b), tsvf.qubit(b + np.pi / 2)]
        avg, m0, _ = tsvf.no_signal(tsvf.SZ, psi, basis, g=0.05)
        each = [tsvf.pointer(tsvf.SZ, psi, f, 0.05)[1] / 0.05 for f in basis]
        print("  future basis at %.1f rad: conditional %7.3f and %7.3f, averaged %.4f (unconditioned %.4f)" % (
            b, each[0], each[1], avg / 0.05, m0 / 0.05))


def cmd_plot(args):
    from .plots import make_all
    for path in make_all(args.out, M=args.histories, seed=args.seed):
        print("wrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m telos")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("summary", "teleology", "plot"):
        s = sub.add_parser(name)
        s.add_argument("--histories", type=int, default=4000)
        s.add_argument("--seed", type=int, default=0)
        if name == "teleology":
            s.add_argument("--capture", type=float, default=0.9)
            s.add_argument("--step", type=int, default=20)
            s.add_argument("--json", action="store_true")
        if name == "plot":
            s.add_argument("--out", default="docs")
    sub.add_parser("boxes")
    w = sub.add_parser("weak")
    w.add_argument("--g", type=float, default=0.001)
    args = ap.parse_args(argv)
    {"summary": cmd_summary, "teleology": cmd_teleology, "boxes": cmd_boxes,
     "weak": cmd_weak, "plot": cmd_plot}[args.cmd](args)


if __name__ == "__main__":
    main()
