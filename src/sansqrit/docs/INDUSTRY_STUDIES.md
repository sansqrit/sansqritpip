# Industry studies

Written by `tools/industry_report.py` with Sansqrit 2.0.0a25 and Python 3.14.3; do not edit it by hand.

Each of the 42 studies compares a method with the established classical one on 10 generated instances that were not used for tuning.
The instances are small and are not data of any company. The QUBO is solved by simulated annealing on a classical computer; no quantum computer was used.

- **Gap**: how much worse the method is than the baseline in the first measure, with a 95 percent bootstrap interval. Negative means better than the baseline.
- **Rules kept**: instances in which the answer keeps every constraint. The gap covers only these.
- **Seconds**: mean time from building the instance to the checked answer, without tuning, on one shared desktop computer.

In 37 of 42 studies the method kept every rule in every instance. In 14 studies it matched the baseline exactly on the instances compared. It was slower in 39 studies. It was better than the baseline in: Spectrum assignment.

| Study | Method | Baseline | Measure | Gap | Rules kept | Seconds, method | Seconds, baseline |
|---|---|---|---|---|---|---|---|
| IND-005 Collateral allocation | QUBO | MILP (HiGHS) | funding cost | 4.6% (1.2% to 9.3%) | 10 of 10 | 0.35 | 0.03 |
| IND-006 Settlement netting | QUBO | MILP (HiGHS) | unsettled value | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.32 | 0.02 |
| IND-022 Operating room scheduling | QUBO | CP-SAT (OR-Tools) | weighted delay | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.35 | 0.01 |
| IND-025 Clinical trial site allocation | QUBO | MILP (HiGHS) | recruitment months | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.23 | 0.02 |
| IND-031 Process flowsheet optimization | hybrid | MINLP (all unit choices, convex program for each) | energy | 7.0% (2.8% to 11.8%) | 10 of 10 | 0.34 | 0.04 |
| IND-035 Mine production scheduling | QUBO | MILP (HiGHS) | npv | 6.0% (1.9% to 10.9%) | 10 of 10 | 0.59 | 0.04 |
| IND-037 Unit commitment | QUBO | MILP (HiGHS) | cost | 22.3% (9.7% to 36.7%) | 10 of 10 | 0.47 | 0.03 |
| IND-040 Storage dispatch | QUBO | MILP (HiGHS) | operating cost | 2.2% (1.2% to 3.3%) | 10 of 10 | 0.65 | 0.02 |
| IND-041 Grid restoration | QUBO | graph optimization (shortest path over repaired sets) | restoration hours | 1.7% (0.3% to 3.6%) | 10 of 10 | 0.34 | 0.00 |
| IND-044 Carbon capture network | QUBO | MILP (HiGHS) | cost per tonne | 3.2% (0.0% to 7.8%) | 9 of 10 | 0.28 | 0.03 |
| IND-046 Pipeline scheduling | hybrid | MINLP (all pump choices, convex program for each) | energy | 1.6% (0.3% to 3.2%) | 10 of 10 | 0.77 | 0.25 |
| IND-048 Refinery blending | QUBO | LP (HiGHS, continuous amounts) | margin | 3.1% (1.1% to 5.3%) | 10 of 10 | 0.22 | 0.00 |
| IND-050 Assembly sequencing | QUBO | CP-SAT (OR-Tools) | cycle time | 1.9% (0.0% to 5.0%) | 10 of 10 | 0.31 | 0.02 |
| IND-051 Vehicle routing | QUBO | OR-Tools routing | distance | 0.1% (0.0% to 0.4%) | 10 of 10 | 0.33 | 0.65 |
| IND-052 Charging coordination | QUBO | MILP (HiGHS) | peak load | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.66 | 0.02 |
| IND-054 Aircraft cargo loading | QUBO | MILP (HiGHS) | payload | 2.1% (0.0% to 4.4%) | 10 of 10 | 0.43 | 0.02 |
| IND-058 Maintenance planning | QUBO | CP-SAT (OR-Tools) | downtime | 0.5% (0.0% to 1.6%) | 10 of 10 | 0.34 | 0.01 |
| IND-061 Production lot sizing | QUBO | MILP (HiGHS) | total cost | 6.0% (0.0% to 14.4%) | 10 of 10 | 0.51 | 0.03 |
| IND-062 Robot task assignment | QUBO | MILP (HiGHS) | cycle time | 58.2% (36.9% to 81.8%) | 10 of 10 | 0.44 | 0.03 |
| IND-066 Container stowage | QUBO | MILP (HiGHS) | handling score | 120.0% (20.0% to 240.0%) | 10 of 10 | 0.75 | 0.04 |
| IND-068 Network design | QUBO | MILP (HiGHS) | landed cost | 7.6% (3.2% to 12.4%) | 10 of 10 | 0.32 | 0.02 |
| IND-070 Last-mile batching | QUBO | CP-SAT (OR-Tools) | cost per delivery | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.37 | 0.01 |
| IND-071 Assortment optimization | QUBO | MILP (HiGHS) | margin | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.24 | 0.02 |
| IND-072 Promotion planning | QUBO | MILP (HiGHS) | incremental margin | 2.6% (0.6% to 4.8%) | 10 of 10 | 0.41 | 0.03 |
| IND-074 Shelf allocation | QUBO | MILP (HiGHS) | profit | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.41 | 0.02 |
| IND-075 Fulfillment assignment | QUBO | min-cost flow (network LP) | cost with penalties | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.38 | 0.01 |
| IND-076 Spectrum assignment | QUBO | graph coloring (DSATUR with local search) | net throughput | -3.4% (-6.2% to -1.3%) | 10 of 10 | 0.26 | 0.00 |
| IND-078 Cell placement | QUBO | MILP (HiGHS) | people covered | 0.0% (0.0% to 0.0%) | 9 of 10 | 0.32 | 0.02 |
| IND-086 Crop planning | QUBO | MILP (HiGHS) | yield value | 1.9% (0.7% to 3.3%) | 10 of 10 | 0.44 | 0.03 |
| IND-088 Cold chain routing | QUBO | OR-Tools routing | total cost | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.34 | 1.26 |
| IND-089 Food formulation | QUBO | LP (HiGHS, continuous amounts) | cost | 48.2% (18.0% to 95.2%) | 10 of 10 | 0.35 | 0.00 |
| IND-090 Irrigation scheduling | hybrid | MILP (HiGHS, continuous amounts) | yield less cost | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.59 | 0.03 |
| IND-091 Transit timetabling | QUBO | CP-SAT (OR-Tools) | waiting minutes | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.28 | 0.05 |
| IND-092 Emergency resource placement | QUBO | MILP (HiGHS) | response coverage | 0.0% (0.0% to 0.0%) | 9 of 10 | 0.31 | 0.02 |
| IND-093 Waste collection | QUBO | OR-Tools routing | cost with penalties | 1.7% (0.0% to 4.9%) | 10 of 10 | 0.39 | 0.56 |
| IND-095 Project scheduling | QUBO | CP-SAT (OR-Tools) | completion time | 2.0% (0.0% to 6.0%) | 10 of 10 | 0.67 | 0.01 |
| IND-097 Site logistics | QUBO | MILP (HiGHS) | delay and cost | 1.7% (0.0% to 3.4%) | 10 of 10 | 0.38 | 0.02 |
| IND-098 Facility allocation | QUBO | MILP (HiGHS) | coverage less cost | 1.7% (0.0% to 5.1%) | 9 of 10 | 0.35 | 0.02 |
| IND-100 Post-quantum migration planning | annealing | CP-SAT (OR-Tools) | risk and cost | 3.9% (0.8% to 7.6%) | 10 of 10 | 0.40 | 0.01 |
| IND-105 Environmental sensor placement | QUBO | MILP (HiGHS) | area covered | 0.0% (0.0% to 0.0%) | 10 of 10 | 0.31 | 0.02 |
| IND-106 Emissions abatement portfolio | QUBO | MILP (HiGHS) | cost per tonne | 17.4% (4.2% to 33.3%) | 10 of 10 | 0.23 | 0.03 |
| IND-107 Cloud workload placement | QUBO | CP-SAT (OR-Tools) | cost with penalties | 8.2% (0.0% to 19.3%) | 9 of 10 | 0.38 | 0.01 |
