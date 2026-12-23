"""A35: verified closures. Tests are in tests/test_a35_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


# ---- matrices and tensors as small pieces; bytes, time and error of each against the ordinary way: formstudy_a35.study
add("AR-054", "lowrank_a35.HMatrix formstudy_a35.study", "Far blocks of a smooth kernel as low rank, with an error limit. 5.8 times smaller at side 1024 but slower than NumPy; larger than the array for noise.")
add("AR-055", "lowrank_a35.HSS formstudy_a35.study", "Nested blocks with an error limit, product and direct solution. 17.7 times smaller for a smooth kernel, products are slower; larger than the array for noise.")
add("AR-057", "lowrank_a35.tucker_fit lowrank_a35.Tucker formstudy_a35.study", "Best subspaces per direction with an error limit; contraction in the small form. 41.7 times smaller and 2.9 times faster on a smooth 32 x 32 x 32 tensor.")
add("AR-058", "lowrank_a35.product_sum lowrank_a35.ProductSum formstudy_a35.study", "Sum of products for a given number of terms, several starts, measured error. It can miss the best fit, which the error then shows. Building is slow.")
add("AR-059", "lowrank_a35.TreeTensor formstudy_a35.study", "Tensors as a balanced tree of small cores with an error limit; entries and contractions without the full tensor. 39 times smaller, not faster in the test.")
add("AR-060", "lowrank_a35.cross_train lowrank_a35.CrossTrain formstudy_a35.study", "A train from chosen samples of a function; the full tensor is never written. The error is checked at random points and is evidence, no limit.")
add("AR-056", "lowrank_a35.function_train lowrank_a35.digits formstudy_a35.study", "Functions on 2^bits points as a train of binary digits, built from samples only. 1,900 times smaller for 2^18 points; the sum was not faster than NumPy.")
add("AR-061", "layouts_a35.KroneckerSum formstudy_a35.study", "Product, exponential, eigenvalues and solution from the parts, equal to the full matrix. 28 times smaller and 1.7 times faster at side 1024.")
add("AR-066", "layouts_a35.Operator layouts_a35.pauli_operator formstudy_a35.Chain formstudy_a35.crossover", "Functions in place of matrices, checked by adjoint and samples; products of approximate operators share one error budget. Crossover sizes are measured.")
add("AR-019", "lowrank_a35.split_operator lowrank_a35.SplitOperator formstudy_a35.split_growth", "Any operator as a sum of products of two halves, with an error limit. Rank, bytes, time and memory next to state simulation; the rank doubles per CNOT across.")
# ---- exact numbers and repeated parts
add("AR-069", "exactforms_a35.Cyclo exactforms_a35.cyclo_product exactforms_a35.fourier", "Exact sums of roots of unity of any order with division, conjugation and square roots of integers; matrix products without rounding.")
add("AR-068", "exactforms_a35.ValueBook formstudy_a35.study", "Each different value once, recognised as an exact number where possible. Same numbers back. 6.5 times smaller for Clifford and T gates, always slower.")
add("AR-070", "exactforms_a35.DyadicMatrix formstudy_a35.study", "Integers with a common power of two, exact products, refusal if numbers do not fit. 16 times smaller for multiples of 1/8, much slower than NumPy.")
add("AR-067", "exactforms_a35.AngleMatrix formstudy_a35.study", "One sum of waves for all angles of a circuit, with exact derivatives. 200 pairs of angles were 1,000 times faster than one by one. The number of terms is limited.")
add("AR-053", "exactforms_a35.BlockBook exactforms_a35.BookMatrix formstudy_a35.study", "Equal blocks once, up to a factor, transposition and conjugation, for all matrices of one book. Same numbers back; smaller only with repeated blocks, slower.")
add("AR-079", "exactforms_a35.LocalBook exactforms_a35.Place exactforms_a35.BlockBook", "Finds stored blocks that differ by a factor, conjugation, transposition, order of qubits or X flips, and gives back the exact block asked for.")
add("AR-071", "exactforms_a35.grammar exactforms_a35.GrammarMatrix formstudy_a35.study", "Repeated pairs become rules; products are done on the rules. 20 times smaller for repeated rows, not faster than NumPy.")
# ---- layouts
add("AR-073", "layouts_a35.Bitmap formstudy_a35.study", "Sets of 32-bit numbers in the official Roaring file format, exchanged with pyroaring in both directions. 14 times smaller and 1.9 times faster than sorted arrays.")
add("AR-076", "layouts_a35.PerfectIndex formstudy_a35.study", "Every key gets its own number without gaps and without stored keys. 20 times smaller, slower than a dictionary. Unknown keys get some number: check them.")
add("AR-075", "layouts_a35.VersionedMatrix layouts_a35.total_bytes formstudy_a35.study", "Old versions stay as they were, new ones share all unchanged tiles. 51 versions took the space of one. Products are much slower than with an array.")
add("AR-072", "layouts_a35.MortonMatrix formstudy_a35.study", "Entries along a Z curve with quick access to square parts; same numbers back. A little smaller than compressed rows for diagonals, products are slower.")
add("AR-077", "layouts_a35.BitMatrix layouts_a35.bit_run formstudy_a35.study", "Products, rank and solutions modulo 2 and classical circuits on 64 cases per word, equal to plain integers. 8 times smaller and 3 times faster.")
add("AR-051", "layouts_a35.SetFamily formstudy_a35.study", "Families of sets as zero-suppressed diagrams: union, intersection, difference, count and search, equal to Python sets. Smaller, slower to search.")
add("AR-064", "layouts_a35.independent_blocks layouts_a35.Blocks formstudy_a35.study", "Finds hidden blocks by connections; eigenvalues, exponential and inverse block by block. Exact. Eigenvalues 37 times faster for blocks of 16.")
add("AR-065", "layouts_a35.sectors formstudy_a35.study", "Blocks by conserved numbers and translations, refused if the matrix does not have the symmetry. Eigenvalues 21 times faster, but larger than compressed rows.")
add("AR-078", "layouts_a35.MixedMatrix layouts_a35.refined_solve formstudy_a35.study", "Precision per block chosen from an error budget with a proven limit; solutions refined to full precision. Half the memory, products not faster.")
# ---- diagrams
add("AR-001", "diagrams_a35.StateDiagram diagrams_a35.run_diagram diagrams_a35.compare_growth", "Diagrams with Pauli words on the edges: one node per qubit for stabilizer states. Equal to full states; time, bytes and growth next to the simulator. Slow Python.")
add("AR-002", "diagrams_a35.TensorDiagrams diagrams_a35.tensor_run", "Tensors as diagrams with sums and contractions, for amplitudes and whole circuits, equal to full arrays. Nodes and time per step are reported.")
add("AR-004", "diagrams_a35.StateDiagram diagrams_a35.run_diagram diagrams_a35.compare_growth", "Diagrams without labels, gates applied directly, equal to full states. Growth, time and bytes next to the other forms. Needs equal amplitudes to be small.")
add("AR-008", "diagrams_a35.StateDiagram diagrams_a35.run_diagram", "The qubit order changes while a circuit runs, by exchanging neighbours and sifting; the state stays the same. Nodes and time with and without are compared.")
add("AR-052 V2-080", "diagrams_a35.compare_growth diagrams_a35.run_diagram", "Bytes and time per gate as vector, nonzero list, train and three diagrams; node counts agree with MQT DDSIM. The vector is the smallest for random circuits.")
# ---- forecasts, each checked on circuits that were not used for learning
add("AR-303", "forecast_a35.Forecast", "Time of a full state from width, depth and gates: median factor 1.12 on 28 new circuits, a constant guess has 1.62. The forecast takes 2% of the run.")
add("AR-304", "forecast_a35.Forecast", "Time of a simulation that depends on the T gates: median factor 1.12 on 10 new circuits, a constant guess has 1.32. No forecast of fault-tolerant hardware.")
add("AR-306", "forecast_a35.entropies forecast_a35.Forecast", "Entropy at every cut; effective rank forecast within a median factor of 1.20 on 28 new circuits, only a little better than a guess (1.25), worst 4.8.")
add("AR-307", "forecast_a35.schmidt_ranks forecast_a35.cuts forecast_a35.Forecast", "Exact ranks, a proven limit from the gates, and a forecast: median factor 1.10 on 28 new circuits against 2.0 for a guess, worst 3.2.")
add("AR-308", "forecast_a35.treewidth forecast_a35.interaction_graph forecast_a35.Forecast", "Lower and upper limits of the treewidth, exact on small graphs. The peak of a contraction is forecast within 1.25; planning takes 10 times the contraction here.")
add("AR-309", "forecast_a35.Forecast", "Time and peak of a contraction: median factors 1.08 and 1.25 on new circuits, guesses 1.64 and 1.41. Planning took as long as the small contractions.")
add("AR-310", "forecast_a35.product_size forecast_a35.Forecast", "Entries of a sparse product before it is made, from random numbers, with time forecasts for new pairs. Error and time of the estimate are reported.")
add("AR-311", "forecast_a35.Forecast", "Largest number of diagram nodes: median factor 1.34 on 28 new circuits, a guess has 1.79. Single circuits were off by a factor of 18.")
add("AR-312", "forecast_a35.hit_rate forecast_a35.measured_hits", "Hits of a cache from past requests, checked with later requests: within 0.05 for three sizes. Assumes that requests keep their frequencies.")
add("AR-313", "forecast_a35.rounding forecast_a35.Forecast", "Error of single precision with a limit and a forecast: median factor 1.21 on 28 new circuits, a guess has 1.40. The forecast takes as long as the run.")
add("AR-314 REV-042", "forecast_a35.LearnedPlanner forecast_a35.workload", "Chooses the engine from learned times. On 14 new circuits 1.007 times the best time, fixed rules 1.066. Planning took twice the run of these small circuits.")
add("GL-037", "forecast_a35.will_fit forecast_a35.Forecast", "Largest memory of a run from its first part: yes, no or unsure for a limit, with a proven maximum. Median factors 1.15 and 1.58, single cases 6 and 20.")
# ---- using results again; cold and warm runs in reuse_a35.reuse_study and fused_a35.block_study
add("GL-033", "reuse_a35.Matrices reuse_a35.Expr reuse_a35.reuse_study", "Equal expressions become one node by exact rules and are calculated once. Measured: half of the products, but slower in total, as naming a matrix reads it all.")
add("GL-034", "fused_a35.Blocks fused_a35.block_study cache_a31.WorkCache", "Three rules for keeping blocks within a limit of bytes, compared cold and warm with gate by gate. Pays from the sixth pass in the test.")
add("GL-035", "reuse_a35.Recipes reuse_a35.reuse_study", "Only what depends on a change is made again, and it stops where a result stays equal. A changed temperature took 0.2 ms in place of 77 ms.")
add("GL-036", "reuse_a35.LocalMeans reuse_a35.reuse_study", "Mean values from a compressed state with kept left and right parts, equal to full states. 59 values in 8 ms cold and 5 ms warm, 136 ms without.")
add("GL-038", "reuse_a35.break_even reuse_a35.BreakEven", "Number of uses after which keeping a product pays, learned from small sizes and checked on others: 5 predicted and 6 measured at 1200, never up to 700.")
add("GL-039", "reuse_a35.SharedStore reuse_a35.reuse_study", "Files for several programs; other secrets, changed and foreign files count as missing. Three programs at once in the test. Not encrypted.")
add("GL-040", "reuse_a35.ToleranceCache reuse_a35.reuse_study", "A result carries its error and is used only for requests that allow it; exact requests never get an approximate one. Cold and warm times are measured.")
# ---- prepared circuits, files and changing forms
add("V2-069", "fused_a35.Transitions", "Which basis states lead to which, kept for all angles, equal to sparse products on small cases. States, edges and bytes per step are reported and limited.")
add("V2-070", "fused_a35.Blocks fused_a35.Plan fused_a35.VERSION", "Blocks of gates as functions of their angles, prepared once for equal structures. Another version or number type never uses old blocks.")
add("V2-071", "parquet_a35.TransitionCatalog parquet_a35.io_study", "Sparse matrices and experiments in Parquet, same numbers back, parts without reading all. Compared with SciPy files and text. Only nonzero entries; full ones refused.")
add("V2-077", "adaptive_a35.AdaptiveState", "Parts of a state as list, vector or diagram, changed during the run. Joined parts keep Bell and GHZ correlations; what does not fit is refused and nothing is lost.")
