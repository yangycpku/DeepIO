"""Write data/paper_runtimes.json: the times to convergence behind the paper's runtime figure and its table of the
conventional method's times, read from the figure script of the research code (read-only), for the figure of
notebook 04.

The script imports `_cost_data()` from code/pmnn/make_note_figures.py under $DEEPIO_RESEARCH, the root folder of the
research code of the paper (not public), without writing anything there (no bytecode files), and records:
  * the conventional method on 48 threads at M = 5-15 and on one thread at M = 5-10 (seconds to convergence of the
    cap loop up to the cap the 1-percent rule selects);
  * its extrapolation at M = 16 (cap 11) and M = 20 (cap 13), a range in seconds;
  * the deep learning method with a table of profits at M = 5-13 (two seeds, one G4 GPU, the polish included);
  * the deep learning method without a table at M = 15-100 (the timing job, one G4 GPU, one run per market size);
  * the average number of firms at the start of a period (exact solutions to M = 15, the NN's industries beyond).
It checks the paper's rounded numbers: 16 to 17 days at M = 20 for the conventional method and 8.1 minutes for the
deep learning method there. Run: DEEPIO_RESEARCH=DIR python dev/make_paper_runtimes.py, then record the hash in
DATA.md (the script prints it).
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True                 # nothing may be written under the research repository
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "paper_runtimes.json"
RESEARCH = "research code of the paper (not public)"


def main():
    if not os.environ.get("DEEPIO_RESEARCH"):
        sys.exit("set DEEPIO_RESEARCH to the root folder of the " + RESEARCH)
    sys.path.insert(0, str(Path(os.environ["DEEPIO_RESEARCH"]) / "code" / "pmnn"))
    import make_note_figures as F                  # noqa: E402  (research code, read-only)
    d = F._cost_data()
    rt = dict(
        description=("Times to convergence of the conventional method and the deep learning method in the quality "
                     "ladder model (Pakes and McGuire 1994), the data of the paper's runtime figure and of its table "
                     "of the conventional method's times. Seconds. Conventional: the cap loop to the cap that the "
                     "1-percent rule selects, on 48 threads or one thread of the G4 host; extrapolated: the cap "
                     "needed at M = 16 and 20, a range. Deep learning with a table of profits (nn_table): two seeds, "
                     "the polish included. Deep learning without a table (nn_no_table): one run per market size. All "
                     "deep learning runs alone on one G4 GPU, time from the first iteration to the stop, accuracy "
                     "measures excluded."),
        sources=dict(paper="Xu and Yang, Markov Perfect Industry Dynamics with Deep Learning: the runtime figure, the "
                           "table of the conventional method's times and the appendix on the implementation (the G4 "
                           "host)",
                     code="make_note_figures.py, _cost_data(), of the " + RESEARCH,
                     extrapolation_points=[list(p) for p in F.EXTRAP_POINTS]),
        host="Google Colab G4 virtual machine: 24 CPU cores, 48 threads, one NVIDIA RTX PRO 6000 GPU",
        conventional=dict(threads48=[dict(M=float(p[0]), Nbar=int(p[1]), seconds=float(p[2])) for p in d["p48"]],
                          thread1=[dict(M=float(p[0]), Nbar=int(p[1]), seconds=float(p[2])) for p in d["p1"]]),
        extrapolated=[dict(M=float(M), Nbar=int(cap), seconds_low=float(lo), seconds_high=float(hi))
                      for M, cap, lo, hi in d["ext"]],
        nn_table=[dict(M=float(M), seconds=[float(x) for x in d["mid"][M]]) for M in sorted(d["mid"])],
        nn_no_table=[dict(M=float(M), Nbar=int(F.NN_LARGE_CAP.get(M, 0)), seconds=float(d["large"][M]))
                     for M in sorted(d["large"])],
        firms_mean=dict(exact={f"{M:g}": float(v) for M, v in sorted(d["nbar_exact"].items())},
                        nn={f"{M:g}": float(v) for M, v in sorted(d["nbar_nn"].items())}),
    )
    ext20 = [r for r in rt["extrapolated"] if r["M"] == 20][0]
    lo, hi = ext20["seconds_low"] / 86400, ext20["seconds_high"] / 86400
    assert ext20["Nbar"] == 13 and 16.0 <= round(lo, 1) and round(hi, 1) <= 17.2, (lo, hi)
    m20 = [r for r in rt["nn_no_table"] if r["M"] == 20][0]
    assert round(m20["seconds"] / 60, 1) == 8.1, m20
    OUT.write_text(json.dumps(rt, indent=1) + "\n")
    sys.path.insert(0, str(ROOT))
    from deepio.data import sha256
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes); conventional at M = 20: {lo:.1f}-{hi:.1f} days; deep learning "
          f"without a table at M = 20: {m20['seconds'] / 60:.1f} min\nsha256 {sha256(OUT)}")


if __name__ == "__main__":
    main()
