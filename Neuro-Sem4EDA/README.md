# Neuro-Sem4EDA

Code and results for the article

> A. Pliatsios, P. Mpatos, and M. Dossis, "Neuro-Sem4EDA: Neuro-Symbolic AI for Fault Prediction and
> Root-Cause Diagnosis in FPGA-Based EDA-IoT Systems," submitted to *IEEE Access*, 2026.

Neuro-Sem4EDA couples a temporal anomaly predictor (LSTM, GRU, TCN or isolation forest) with the
Sem4EDA knowledge graph. When the predictor raises an alert, a bridge turns the alert and a qualitative
abstraction of the recent telemetry into RDF assertions. SPARQL rules then combine them with design facts
from Vivado utilization, timing and power reports, and return a ranked root cause and a corrective
action. The evaluation uses a physics-based co-simulation with injected faults of known cause.

## Repository layout

```
ns.py                  runs a script of src/ in one configuration (see below)
src/                   shared code: knowledge graph and rules, bridge, predictors, experiments
configs/
  e1_synthetic/        E1: synthetic design facts
  e2_real_reports/     E2: real Vivado reports (HLSFactory), relative slack model, Eq. (8)
  e3_real_calibrated/  E3: real reports, timing calibrated with measurements of Salami et al. (DSN 2020)
  model_mismatch/      E3 with a perturbed simulator (sensitivity to model mismatch)
    sim.py             the configuration's simulator (the only file that differs between configurations)
    out/               archived results of the runs reported in the paper (JSON and Markdown)
figures/               scripts that combine several configurations into the paper's figures
ontology/              the Neuro-Sem4EDA OWL 2 ontology (Turtle)
data/fetch_data.py     downloads the HLSFactory data used by E2, E3 and model_mismatch
data/generated/        episodes and telemetry produced by the co-simulation, as CSV
```

The experiment code is the same in every configuration. Only the simulator changes, so each experiment
runs in a configuration through `ns.py`:

```
python ns.py <configuration> <script> [arguments]
```

The script then uses that configuration's `sim.py` and reads and writes `configs/<configuration>/out/`.

## Setup

Python 3.11 or newer. The paper's runs used Python 3.13 on a CPU-only machine (2 vCPU, 8 GB RAM).

```
pip install -r requirements.txt
python data/fetch_data.py
```

`fetch_data.py` downloads `design_space_v2.csv` from
[UT-LCA/ML4Accel-Dataset](https://github.com/UT-LCA/ML4Accel-Dataset) at commit `766b1c0` and checks its
SHA-256 checksum. The file is not redistributed here. Please cite HLSFactory (Abi-Karam et al., MLCAD 2024)
if you use it.

## Reproducing the results

Seed 0 was the development seed on which the rule base was refined. Seeds 1 to 5 are the ones reported.
Each seed generates 1,200 training, 300 validation and 500 test episodes, deterministically from the seed.
On a two-core CPU, one seed of `run` takes several minutes per predictor.

| Paper result | Commands |
|---|---|
| Detection (F1, lead time, false alarms), threshold sweep, root-cause accuracy, KG completeness | `python ns.py e1_synthetic run 1 2 3 4 5` then `python ns.py e1_synthetic aggregate` |
| Sensor noise and prediction horizon | `python ns.py e1_synthetic robustness_noise_horizon` |
| Supervised baselines, label efficiency, degradation-tolerant rules | `python ns.py <config> supervised_and_degradation` then `python ns.py <config> supervised_and_degradation_agg` |
| Margin-aware rule NS5 | `python ns.py <config> margin_rule_ns5` |
| Bridge equivalence (SPARQL vs. vectorized), latency and cost | `python ns.py e1_synthetic equivalence_and_cost`, `python ns.py e2_real_reports equivalence_real` |
| Real design data (E2, E3) | `run 1 2 3 4 5` and `supervised_and_degradation` in `e2_real_reports` and `e3_real_calibrated`, then `python figures/summarize_real_vs_synthetic.py` and `python figures/fig_real_data.py` |
| End-to-end analysis and rule-initiated alerts | `python ns.py <config> end_to_end` for E1, E2 and E3, then `python figures/fig_end_to_end.py` |
| Illustrative cases | `python ns.py e3_real_calibrated run 1`, then `python figures/fig_cases.py` |
| Sensitivity to model mismatch | see below |
| Persistent diagnosis history (graph database) | `python ns.py e3_real_calibrated run 1`, then `python ns.py e3_real_calibrated history_store 1` |

Model mismatch: `MM` sets the mismatch level (0 to 1) and `MM_PARTS` the perturbed parameters
(`power`, `leak`, `tau`, `gv`; all by default).

```
MM=0    python ns.py model_mismatch model_mismatch_run m000
MM=0.5  python ns.py model_mismatch model_mismatch_run m050
MM=1 MM_PARTS=leak SEEDS=1,2,3 python ns.py model_mismatch model_mismatch_run p_leak
python ns.py model_mismatch model_mismatch_agg m000 m025 m050 m100 p_power p_leak p_tau p_gv
python figures/fig_model_mismatch.py
```

Scripts that need trained models (`equivalence_and_cost`, `equivalence_real`, `figures/fig_cases.py`)
read the models that `run` caches in `out/cache_seed<k>.pkl`. These caches are not part of the
repository, so run `run` for the seed first. `end_to_end` retrains the LSTM if no cache exists.

### Ontology

`ontology/neuro-sem4eda.ttl` is the OWL 2 DL ontology used by the knowledge graph, the rules and the
diagnosis history: 50 classes, 26 object properties, 30 data properties and 18 named individuals, in five
modules (sensing aligned with SOSA/SSN; hardware and EDA design; prediction; diagnosis; diagnosis history).
Each term is annotated with `sem:introducedIn` (Sem4EDA, the conference version, or the journal article),
and data properties with their units. The IRIs use the namespace of the code, `http://example.org/sem4eda#`.

```
python ns.py e3_real_calibrated check_ontology
```

checks that every class and property the code writes is declared in the ontology and, if `owlready2` and
Java are available, that ontology and data are consistent (HermiT reasoner).

### Persistent diagnosis history

`src/history.py` keeps an append-only history of the bridge's decisions in an
[Oxigraph](https://github.com/oxigraph/oxigraph) RDF store on disk. Each record holds the alert (confidence,
trends), the diagnosis (root cause, recommended action) and the design facts of the block, with timestamps
(`sosa:resultTime`, `prov:generatedAtTime`) and the decision status (`sem:Diagnosed` or `sem:Withheld`).
A confirmed failure is stored as a `sem:FailureEvent` (time, failure mode, confirmed cause), linked to the
diagnosis it confirms with `sem:confirmedBy` and `sem:isCorrect`.

`src/history_store.py` runs the test episodes of one seed through the SPARQL bridge, writes the store to
`out/history_seed<k>/`, measures the cost of persisting, and answers example history queries (accuracy per
confirmed cause, lead times, missed failures per mode, withheld alarms without a failure). Its results for
E3, seed 1, are archived in `configs/e3_real_calibrated/out/history_seed1.json`. The data and queries are
standard RDF and SPARQL 1.1, so they also work on Apache Jena Fuseki.

### Archived results

`configs/*/out/` contains the results of the runs reported in the paper. Aggregation and figure scripts
work on them directly, without re-running the experiments. For example:

```
python ns.py e1_synthetic aggregate          # writes out/RESULTS.md and out/tables.tex
python figures/fig_end_to_end.py             # writes figures/out/fig_end_to_end.pdf
```

### Data as CSV

`data/generated/` contains, for E1, E2 and E3, all 2,500 test episodes of seeds 1-5 (injected cause,
failure, onset and failure times, design facts of the block) and the 1-minute telemetry of the test
episodes of seed 1. The columns are described in `data/generated/README.md`. These files are for
inspection without running the code. The experiments regenerate all data from the seeds.

### Reproducibility notes

- LSTM training on CPU is not bit-reproducible across runs. Re-running seed 1 reproduced the GRU, TCN,
  isolation-forest and rule-based results exactly, and the LSTM's episode-level F1 within 0.022.
- The supervised baselines, the degradation-tolerant rules and rule NS5 re-run the LSTM pipeline. All
  comparisons inside these scripts are therefore paired within the same run.
- In the code the rules are named R1 to R5. In the paper they are NS1 to NS5, to distinguish them from
  the Sem4EDA rules R1 to R10. Some output files keep internal experiment numbers (`e4_retrain.json`,
  `e5.json`, `e6.json`, `e7.json`).

## Citation

If you use this code, please cite the article above, together with the conference version and Sem4EDA:

- P. Mpatos, A. Pliatsios, and M. Dossis, "Neuro-Sem4EDA: A neuro-symbolic architecture for explainable
  fault prediction in EDA-IoT systems," in *Proc. SEEDA-CECNSM*, 2026, to be published.
- A. Pliatsios and M. Dossis, "Sem4EDA: A knowledge-graph and rule-based framework for automated fault
  detection and energy optimization in EDA-IoT systems," *Computers*, vol. 15, no. 2, Art. no. 103, 2026,
  doi: 10.3390/computers15020103.

## License

The code is released under the MIT License (see `LICENSE`). The HLSFactory data keep the terms of their
original repository.

## Contact

Antonios Pliatsios, University of Western Macedonia, aff01528@uowm.gr
