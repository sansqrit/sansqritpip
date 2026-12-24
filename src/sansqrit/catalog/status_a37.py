"""A37: verified closures. Tests are in tests/test_a37_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


# ---- one call, loading rows, comparisons
add("REV-035", "automl_a37.AutoQML", "One call tries circuits, quantum kernels and classical methods with equal trials, takes the simplest good one and scores it once on rows kept back. Often a classical method wins, and it says so.")
add("REV-036", "automl_a37.encoding_study automl_a37.embed", "Angles, bits, amplitudes and repeated angles with equal trials next to a classical kernel; validation rows choose the way of loading. Up to 8 features.")
add("V2-028", "automl_a37.embed automl_a37.Embedding", "Circuits from rows in four ways. Shapes and values are checked, rows without a direction are refused, and the length lost by amplitudes is returned.")
add("REV-039", "automl_a37.kernel_errors", "Measured, repaired and shortened kernels against the exact one: errors of entries, smallest eigenvalue, change of predictions on held-out rows, pairs and shots.")
add("REV-046", "automl_a37.benchmark", "Each quantum method against the best classical one with equal trials and at least three seeds; losses are printed first. No clear win on three made-up data sets.")
add("REV-040", "automl_a37.same_in_all_frameworks torch_a28.QuantumLayer jax_a28.jax_model keras_a37.CircuitLayer", "One circuit trained in NumPy, PyTorch, JAX and PennyLane from one start gives the same weights to 1e-9; saved PyTorch and Keras models predict the same.")
add("AR-295", "automl_a37.AutoQML automl_a37.benchmark", "Runnable example with fixed seeds, classical methods on the same rows and all trials in the report. Small made-up data, simulated circuits; stated in the result.")
# ---- quality, growing, making smaller, searching
add("AR-236", "quality_a37.expressibility quality_a37.haar_divergence quality_a37.quality_study", "Distance from random states with the floor of a finite sample; agrees with cases of known value. Next to the trained error it predicted little (rank correlation 0.25).")
add("AR-237", "quality_a37.entangling quality_a37.meyer_wallach quality_a37.quality_study", "Mean entanglement of single qubits, exact or from counted shots without bias, equal to known states; set beside trained errors, training cost and classical methods.")
add("REV-041", "quality_a37.diagnose", "Slopes over several widths with an interval for the exponent. Deep circuits are called a plateau, shallow ones trainable, and unread weights are named.")
add("AR-239", "design_a37.grow design_a37.growth_study", "Gates put in one by one where they lower the error most, against random growth, a layered circuit with as many runs, and classical methods. The classical kernel is better.")
add("AR-241", "design_a37.prune design_a37.prune_study", "Gates removed while the error stays within a limit; better than random removal, next to a classical network made smaller. Circuits for a device are counted.")
add("V2-043", "design_a37.search_circuits design_a37.rebuild design_a37.search_study", "Evolution, random and classical search with equal trials, steps and rows. Each trial keeps parent, change, seed and weights and can be made again; one held-out score.")
add("AR-228", "attention_a37.attention_net attention_a37.attention_study attention_a37.with_shots", "One block whose attention comes from overlaps, with checked derivatives, shots and circuits per row. As good as classical attention on a lookup task, not better.")
# ---- derivatives and training
add("AR-243 V2-024", "traingrad_a37.train_gradient traingrad_a37.gradient_study traingrad_a37.minimise_energy", "Adjoint derivatives, also through tensor trains with a proven error limit; equal to shifts and full states. Memory of kept states is reported. Slower than full states up to 10 qubits.")
add("V2-036", "generative_a24.metric_from_shots generative_a24.descend", "Metric from shots of shifted overlaps next to the exact one: small steps stay within 0.03 of the exact path, and the shots of the metric are reported.")
add("AR-242", "train_a28.shot_training", "Shots grow when noise exceeds the slope, with a fixed number of shots as the reference and one budget for both. Not always better; both results are given.")
add("AR-240 V2-044", "train_a28.transfer_study", "A kept first layer with a circuit head or a classical head of the same size, the same split for all, several seeds, and controls without transfer.")
add("REV-043", "families_a28.tensor_study", "A small tensor network as a model, next to a network of about the same size, a kernel and a linear method: accuracy and numbers stored for each.")
# ---- frameworks and pages
add("V2-031", "torch_a28.QuantumLayer", "Trains a classifier next to a linear one on the same rows; derivatives equal finite differences, and state_dict restores the same outputs. Processor only.")
add("V2-032", "jax_a28.jax_model", "Batches, compiled calls and derivatives equal single rows and the package's own simulator to 1e-12. Processor only.")
add("QML-049 CG-026", "keras_a37.CircuitLayer keras_a37.tensorflow_model", "TensorFlow function with first and second derivatives and a Keras layer that trains and is saved and loaded with equal outputs. TensorFlow 2.22, Python 3.12, processor only.")
add("V2-178", "pages_a37.designer_page pages_a37.read_design pages_a37.design_model", "Page to place gates, name angles and move values. Python reads the file, calculates the same result and can train it. Up to 10 qubits, no measurements.")
add("V2-179", "pages_a37.training_page pages_a37.train_logged pages_a37.watched", "Charts and tables from the events of a real run and nothing else. Failures show the reason, vanished runs are marked, restarts and left-out readings are counted.")
# ---- running models
add("REV-044", "modelops_a28.ModelRegistry modelops_a28.Predictor", "Training again with the recorded seed gives the same file, byte for byte; a changed file is refused, and a loaded model must give its recorded outputs.")
add("REV-045", "modelops_a28.serve_stream", "Replayed events get an answer before the deadline: a late or failing model is replaced by the fallback, and each answer names its method and reason.")
