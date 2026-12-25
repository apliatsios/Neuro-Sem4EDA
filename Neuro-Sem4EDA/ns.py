"""Run an experiment script of Neuro-Sem4EDA in one of the paper's configurations.

Usage:  python ns.py <config> <script> [arguments]

  <config>  e1_synthetic | e2_real_reports | e3_real_calibrated | model_mismatch
  <script>  a module in src/ (without .py), e.g. run, aggregate, end_to_end

The script runs inside configs/<config>/, so it uses that configuration's simulator (sim.py)
and reads and writes results in configs/<config>/out/.

Examples:
  python ns.py e1_synthetic run 1 2 3 4 5
  python ns.py e1_synthetic aggregate
  MM=0.5 python ns.py model_mismatch model_mismatch_run m050
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIGS = sorted(d for d in os.listdir(os.path.join(ROOT, "configs"))
                 if os.path.isfile(os.path.join(ROOT, "configs", d, "sim.py")))
SCRIPTS = sorted(f[:-3] for f in os.listdir(os.path.join(ROOT, "src")) if f.endswith(".py"))


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in CONFIGS or sys.argv[2] not in SCRIPTS:
        print(__doc__)
        print("Configurations:", ", ".join(CONFIGS))
        print("Scripts:", ", ".join(SCRIPTS))
        sys.exit(1)
    cfg, script = sys.argv[1], sys.argv[2]
    cfg_dir = os.path.join(ROOT, "configs", cfg)
    os.makedirs(os.path.join(cfg_dir, "out"), exist_ok=True)
    os.chdir(cfg_dir)
    sys.path[:0] = [cfg_dir, os.path.join(ROOT, "src")]   # configuration's sim.py first, then shared code
    sys.argv = [script + ".py"] + sys.argv[3:]
    runpy.run_path(os.path.join(ROOT, "src", script + ".py"), run_name="__main__")


if __name__ == "__main__":
    main()
