"""A28: verified closures only. Tests are in tests/test_a28_*.py, measurements in docs/LEARNING_RESULTS.md."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a if not a.startswith("tools/") else a for a in apis.split()], note)


# ---- derivatives
add("GL-052", "autodiff_a28.pullback autodiff_a28.quantum autodiff_a28.check_gradient", "One pass forward and one back give all derivatives by weights and features. They agree with shifted circuits and with differences; held-out comparisons with classical methods are in the results.")
add("GL-053", "autodiff_a28.shift_rule", "Exact derivatives from shifted circuits only: two for a rotation, four for a controlled one, with the number of circuits. Also from shots, with the spread that theory predicts.")
add("GL-054", "autodiff_a28.Var autodiff_a28.gradient autodiff_a28.minimise", "Reverse derivatives through complex and real arrays, mixed with circuits, checked against differences. All trained models here, also the classical ones, use it.")
add("GL-055 QML-024", "train_a28.gradient_spread train_a28.layerwise_study", "Variance of the derivative by width with intervals, next to a classical network. Random, small and layer-by-layer starts are compared with the same number of circuit runs.")
add("GL-056", "train_a28.shot_training", "Shots grow only when the noise of the derivative is larger than the derivative; the predicted noise agrees with the real spread. Compared with fixed shots and linear regression at equal budgets.")
add("GL-057", "train_a28.state_metric train_a28.natural_study", "The metric handles shared weights, trained scales and controlled gates, checked against differences. Plain, Adam and natural steps are compared on held-out rows with regression, and the extra circuits are counted.")
add("MR-020 GL-041", "learned_a28.ParameterSweep tools/learning_report.py", "The structure is prepared once and many settings run together. Cold and warm preparation, values and derivatives are measured against new circuits; expressions and points where terms vanish are checked.")
add("MR-021", "learned_a28.ParameterSweep", "Exact derivatives by parameters that many gates share, also inside expressions, checked against differences. The circuits needed on a device are counted; memory limits are enforced.")
add("GL-042", "learned_a28.ParameterSweep tools/learning_report.py", "Forty random structures: none of the kept plans is used again and all results stay right. The measured time shows that keeping plans brings nothing there.")
add("QML-029", "learned_a28.compile_model learned_a28.CompiledModel", "Joins turns, removes pairs and drops what nobody measures. Outputs and derivatives are the same for 44 models; the time to compile and the circuits saved are reported.")
# ---- models
add("GL-049", "study_a28.circuit_net study_a28.compare", "Classifiers and regressors with a trained slope and offset. Seven kinds of circuit methods against seven classical ones with equal trials on four formula-made and two real data sets: no clear winner.")
add("QML-013", "study_a28.hybrid_net torch_a28.QuantumLayer", "Classical layer, circuit and classical layer trained together with checked derivatives, in the package's own code and in PyTorch, where the trained model is saved and loaded with equal outputs.")
add("GL-050", "torch_a28.QuantumLayer", "PyTorch layer on the CPU. gradcheck passes, 32-bit weights stay 32 bit, and saved weights are refused by other circuits. Second derivatives and GPU tensors raise an error. A GPU was not tested, so QML-046 stays open.")
add("GL-051 QML-047", "jax_a28.jax_model jax_a28.jax_callback jax_a28.transformations", "A native JAX function and one with a custom reverse or forward rule. Values and derivatives agree. A report tries eight transformations on each and gives JAX's reason for those it refuses.")
add("QML-048", "sklearn_a28.QuantumClassifier sklearn_a28.QuantumRegressor", "Both pass scikit-learn's own estimator checks and work in pipelines, cross-validation and searches. Scaling is learned from the rows given to fit. Kernels work directly in SVC. Two classes only.")
add("QML-050", "families_a28.to_qiskit families_a28.from_qiskit families_a28.to_pennylane families_a28.from_pennylane", "Trainable circuits in both directions. Outputs and derivatives agree with Qiskit and PennyLane for five models. Everything unsupported is listed in one error; nothing is dropped.")
add("QML-014", "families_a28.image_study", "Next to a classical convolutional network and logistic regression on the same rows, with the variance of derivatives by size for both kinds of circuit.")
add("QML-015", "families_a28.sequence_study families_a28.reservoir", "Recurrent circuit and quantum reservoir against a recurrent network, an echo-state network and linear regression. Every test lies after all rows used for training and choice.")
add("QML-016", "families_a28.graph_study families_a28.weisfeiler_lehman", "Against message passing and the Weisfeiler-Lehman kernel on the same splits. The kernel is checked by hand, also for the pair of graphs it is known not to tell apart.")
add("GL-058 QML-045", "study_a28.tensor_net families_a28.tensor_study", "A trained chain of tensors against networks of about the same size, a kernel and a linear method. The result says that the calculation is classical.")
add("QML-017", "train_a28.ensemble train_a28.ensemble_study", "The mean of several circuits against one long training, single members and a classical ensemble, with the same number of training steps in total.")
add("QML-026", "train_a28.Noise train_a28.NoisyModel train_a28.noise_aware_study", "Exact outputs and derivatives with noise after each gate, checked against Kraus operators. Results on held-out rows with and without noise have standard errors and the name of the calibration. No device was used.")
add("QML-040", "train_a28.transfer_study", "The first layer comes from a larger data set, then a circuit or a classical head of about equal size is trained. Untrained first layers and training from scratch are the controls.")
# ---- kernels
add("QML-031", "kernels_a28.ProjectedKernel kernels_a28.FidelityKernel", "Kernels from local observables, checked against exact density matrices, and compared on held-out rows with tuned classical methods.")
add("GL-045", "kernels_a28.feature_map kernels_a28.TrainedKernel", "Feature maps with a trained scale for each angle, checked derivatives, and held-out comparisons with the untrained map and classical kernels.")
add("QML-034", "kernels_a28.TrainedKernel kernels_a28.alignment", "The feature map is fitted to the labels of training rows only: changed test rows change nothing. Repeated seeds, next to classical kernels.")
add("GL-046", "kernels_a28.KernelBlocks", "Finished blocks are kept by model, weights, rows and shots. New rows need new blocks only, and results equal the direct ones. Cold and warm times are reported, also where keeping blocks is slower.")
add("GL-047", "kernels_a28.repair kernels_a28.RepairedKernel", "Clipping, shifting or the nearest correlation matrix, with the size of the change. New rows get the same treatment. Compared on held-out rows with 200 shots per entry.")
add("QML-033 GL-048", "kernels_a28.LandmarkKernel kernels_a28.landmark_study", "Error, pairs, storage and time by number of landmarks, next to the full kernel and the best possible error. Accuracy on held-out rows is in the results.")
add("GL-044 QML-011", "train_a28.embeddings train_a28.embedding_study", "Angle, amplitude and layered loading with qubits and gates for each. Every way gets the same trials; validation rows decide and test rows are used once.")
# ---- rows without labels, samples, decisions
add("QML-037", "train_a28.novelty_study train_a28.kernel_novelty train_a28.isolation_forest", "Precision and false reports of a quantum kernel, an RBF kernel, an isolation forest and an autoencoder, trained on normal rows and tested on new ones.")
add("QML-038", "train_a28.cluster_study train_a28.kernel_clusters", "Stability between seeds, silhouette and agreement with known groups for quantum, RBF and plain distances, with equal numbers of kernel entries and starts.")
add("GL-059", "train_a28.neural_energy", "A small network as wave function of an Ising chain, against the exact energy, a product state and a circuit, with checked derivatives and new samples.")
add("QML-042 GL-068", "train_a28.generator_study", "Experimental. Distance to held-out samples, diversity and spread over seeds for a generator with a judge, next to an autoregressive model, independent bits and the data itself.")
add("QML-044", "train_a28.generator_study train_a28.tempered_samples", "Thermal states trained on small known distributions, compared with a classical Boltzmann machine and a tempered sampler that is checked against exact probabilities.")
add("QML-043", "train_a28.compression_study", "Fidelity on held-out states by number of qubits kept, next to the best classical projection, with gates, circuit runs and stored numbers.")
add("QML-039", "train_a28.policy_study", "A circuit as policy against a table policy and Q-learning after the same numbers of episodes: value, variance over seeds and episodes needed for a goal.")
# ---- learned choices
add("GL-060 QML-028", "learned_a28.SimulatorChooser", "Learns the time of three simulators from runs on the computer in use. Memory is calculated, not predicted, and nothing above the limit is offered. Tested on new circuits against the usual rule and the best choice.")
add("GL-061", "learned_a28.OrderLearner learned_a28.Network", "Learns contraction orders from the best orders of small networks. Tested on larger new ones against the greedy rule and the optimum; the cheaper of the two known costs is used.")
add("GL-062", "learned_a28.KeepLearner learned_a28.replay", "Learns from past requests what a cache should keep. Tested on new request lists against LRU, greedy dual size and a policy that knows the future.")
# ---- task, evidence, release
add("QML-001", "modelops_a28.MLTask", "States columns, target, group and time. Wrong labels, wrong shapes and columns that give the answer away are refused, and splits never share a row or a group.")
add("GL-067", "modelops_a28.MLTask study_a28.compare", "Scaling, landmarks, kernels and choices come from training and validation rows; tests change the test rows and nothing else moves. Groups stay together and series are tested forward in time.")
add("QML-004", "modelops_a28.data_quality", "Missing and unusual values, repeated rows, shares of labels and the reliability of measured columns. Coverage below the stated minimum is an error.")
add("QML-005 GL-066", "modelops_a28.resource_audit", "Circuits, state preparations, shots, gates and classical operations for training and prediction, checked by counting, next to the cost of logistic regression.")
add("QML-006", "modelops_a28.reduction_study modelops_a28.Reducer", "Quality against the number of features and qubits with the same splits and trials. The reduction is learned from training rows only.")
add("QML-027", "study_a28.compare modelops_a28.ExperimentLog", "Every family gets the same number of trials. Validation rows choose, a fixed test part is used once, and a digest of the whole history shows that a repeat is identical.")
add("QML-035", "study_a28.compare study_a28.classification_metrics", "Accuracy, F1, AUC and calibration error against tuned classical models, on formula-made data and on real tumour data with 160 rows.")
add("QML-051", "modelops_a28.Predictor", "One JSON text with versions, needed packages, a digest and test inputs. Changed files, missing packages, other formats and models with other outputs are refused with the reason.")
add("QML-052", "modelops_a28.ExperimentLog", "Settings, seed, digest of the data, versions and results per run; failed runs are kept. A repeat is compared within a tolerance, and new seeds within their spread.")
add("QML-053", "modelops_a28.group_report", "Counts, quality and gaps per group, with a warning for small groups. Gaps above the stated limits are an error. It measures; it does not decide what is fair.")
add("QML-054", "modelops_a28.choose_model", "Chooses only from finished comparisons and gives the reason for every family not taken. Families without evidence are named and never chosen; the simplest one within the spread wins.")
add("QML-059", "modelops_a28.PilotGate", "Conditions are written and get a digest before anything is measured. The result must beat tuned classical methods by the stated margin and be repeated by a second run.")
add("QML-056 GL-063", "modelops_a28.ModelRegistry modelops_a28.Predictor", "Versions that never change, a shadow whose answers are compared but never written out, release by a second person, and a way back to the earlier version exactly as it was.")
add("QML-057 GL-065", "modelops_a28.serve_stream", "Every batch gets an answer before its deadline: from the model, or from the fallback if the model is late or fails. Each answer says which one it was.")
add("GL-064", "modelops_a28.DriftMonitor", "Tests every feature, the predictions and the errors of each window. The rate of false alarms was measured without drift and the rate of detection with it.")
add("QML-058", "modelops_a28.PrivacyGate modelops_a28.private_fit", "Sensitive values, also as angles, go only to approved providers. Training with clipped derivatives and noise states its privacy guarantee.")
