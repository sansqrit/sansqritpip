"""A27: verified closures only. Tests are in tests/test_a27_*.py, measurements in docs/MATRIX_STORAGE_RESULTS.md."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a if not a.startswith("tools/") else a for a in apis.split()], note)


# ---- the file format
add("MS-001", "smx_a27.encode_smx smx_a27.SmxFile smx_a27.write_smx", "Versioned files with a digest for the header and every part, in six layouts. All layouts and codecs return the same matrix exactly; other versions, changed bytes, forged headers and compressed bombs are refused.")
add("MS-003", "smx_a27.encode_smx", "Every double keeps its bits, also negative zeros and the smallest numbers. NaN, infinity and integers beyond 2^53 are refused instead of being rounded.")
add("MS-007", "smx_a27.encode_smx", "Coordinates of up to 500 bits, checked against dense matrices. The report lists the real size of coordinates, rows, columns, blocks and bitmaps for the same matrix.")
add("MS-008", "smx_a27.encode_smx", "Compressed rows, columns and dense blocks. Pointer and index arrays equal SciPy's, products agree, and the bytes for pointers are counted.")
add("MS-011", "smx_a27.encode_smx", "Bitmap tiles of 8 to 256 rows. 'auto' encodes all candidates and takes the smallest file, or the one that unpacks the least for one entry.")
add("MS-012", "smx_a27.SmxFile", "The header holds the rectangle of each part, and positions inside are short offsets. A question for an entry, rows or a window reads only the parts that can answer it, also with 500-bit positions.")
add("MS-015", "smx_a27.compress smx_a27.decompress tools/matrix_report.py", "Byte and bit shuffling with zlib, and with Zstandard on Python 3.14. Size, speed and peak memory are measured on four kinds of data. LZ4 is not included.")
add("MS-025", "smx_a27.SmxFile", "A product holds one part at a time: traced memory stayed under 1.5 MB for 5 MB of data. The bytes read per byte asked for are measured for five part sizes. A part above the limit is refused.")
add("MS-027", "smx_a27.SmxFile tools/matrix_report.py", "Files can be mapped into memory. Time, throughput and peak memory are measured for mapped files, normal files and SciPy in memory; mapping helped only a little.")
add("MS-030", "smx_a27.SmxFile security.gunzip", "Ten binary formats of the package got 400 forgeries each with recomputed digests, plus bombs. This found and fixed unlimited unpacking in cluster workers and stored artifacts, and crashes on nested headers.")
# ---- stores, tokens, exchange
add("MS-004", "store_a27.BlobStore store_a27.MatrixArchive", "Files named by their digest. Positions and values are separate, so matrices with equal positions share them and a changed value adds two small files. Changed content is refused.")
add("MS-005", "store_a27.to_token store_a27.from_token", "Texts for QR codes: a matrix, a recipe or the digest of stored content. Missing content, damage and texts over 4,296 letters are refused. The package makes the text, not the picture.")
add("MS-006", "store_a27.to_token store_a27.from_token", "Small matrices and recipes for Pauli products, phases and shifts are rebuilt from the text alone. Bytes and letters are reported.")
add("MS-017", "store_a27.shrink_state store_a27.loss_report", "Rounded amplitudes with limits for infidelity, probabilities and expected values, measured before storing. The bounds held for random observables and events. Exact formats never use it.")
add("MS-018", "store_a27.encode_sweep store_a27.read_sweep", "Snapshots of a sweep as changed bits, returned exactly. Size and time are compared with storing each alone; if every number changes, nothing is saved.")
add("MS-028", "store_a27.MatrixArchive", "Parts are fetched one by one and checked. After a writer was killed no half matrix was visible, and repeating it added only what was missing.")
add("MS-029 ME-055", "store_a27.write_parquet store_a27.read_parquet", "Entries of many matrices in Parquet: positions of 500 bits as 63 sortable bytes, real and imaginary parts as doubles. Filters skip row groups. Size and search time are compared with compressed JSON.")
add("MS-031", "store_a27.export_matrix store_a27.import_matrix", "NPZ and Matrix Market. After writing, the file is read back and compared bit by bit; a matrix that the format cannot hold is refused.")
add("ME-045", "store_a27.prune_state", "Nothing is dropped unless a limit is given. The lost probability, which equals the infidelity, and the numbers kept and dropped are reported.")
add("ME-058 MR-014", "store_a27.PlanCache", "Results on disk within a limit of bytes. Only what takes longer to build than to read is kept, and what saves the least time per byte goes first. Lost or damaged entries are built again. Hits, evictions and saved time are reported.")
add("LUT-19", "store_a27.PlanCache", "Eight threads and two processes used one cache at the same time: every answer was right, the byte limit held, and no forgotten files remained.")
# ---- products
add("MS-002", "product_a27.ProductPlan", "Positions and values are separate. One plan served 1,000 sets of coefficients, each equal to a fresh dense product within rounding.")
add("MS-024 MR-019", "product_a27.product product_a27.forecast", "Chooses between moving rows, dense arrays and compressed rows by forecast time, and gives the reason, forecast and real time and the cost of conversion. Refuses if no route fits the limit.")
add("MR-001 MR-027 MS-034", "product_a27.ProductPlan tools/matrix_report.py", "Building and binding a plan next to SciPy, with medians, intervals, 95th percentiles and process memory. The plan paid off only for the smallest case, so it is never chosen automatically. No GPU was measured.")
add("MR-003", "product_a27.ProductPlan tools/matrix_report.py", "The same product read from a formula in Python, bound with NumPy, computed by SciPy and by BLAS. A stored formula saves the search for positions, not the multiplications.")
add("MR-007 LUT-10", "product_a27.forecast product_a27.product", "Exact number of multiplications and an upper bound of the result before anything is allocated. Outer products and random circuits that grow too much are refused; measured memory stayed below the forecast.")
add("MR-008", "product_a27.ProductPlan product_a27.product_error", "A result that cancels keeps its place and can become nonzero with other values. Errors are measured against exact fractions and stay within the usual rounding bound.")
add("MR-010", "product_a27.ProductPlan smx_a27.SmxFile store_a27.read_parquet", "Positions of 500 bits, also around 2^63 and 2^64, stay exact in products, files, stores, tokens and Parquet.")
add("ME-036", "product_a27.exact_product product_a27.product_error", "Products in exact complex fractions, since every double is a fraction, and the measured error of a rounded result. Slow, and limited to 100,000 multiplications by default.")
add("LUT-13 MR-016", "smx_a27.SmxFile store_a27.read_parquet tools/matrix_report.py", "Reading, digest, unpacking and placing are measured separately, and one row is timed in memory, a kept part, a file and Parquet. Products open no files, which a test enforces.")
# ---- circuits
add("ME-046", "lower_a27.lower", "Circuits from the language, the builder and OpenQASM 2 and 3 become the same local matrices, equal to the dense operator on random circuits. Gates on up to 8 qubits; measurements only at the end.")
add("MR-002", "lower_a27.lower lower_a27.LoweredCircuit", "Gates act on the basis states that have an amplitude. Amplitudes before and after each step and all multiplications are counted; no matrix of the full register is built.")
add("MR-011", "lower_a27.lower tools/matrix_report.py", "Moves and phases as rules on bits for up to 500 qubits, with inverses and distant qubits. Compared with explicit sparse matrices, which were faster for small registers and need far more memory.")
add("MR-018", "lower_a27.lower", "Gates are joined only if the forecast of multiplications drops. Both numbers are kept for each decision; steps, multiplications, moved amplitudes and the largest state can be compared with and without it.")
add("MS-014", "lower_a27.LoweredCircuit store_a27.to_token", "Angles stay symbolic, also shared ones and expressions, and are bound to one structure. Checked at random angles and at 0 and pi, where entries vanish. Phase recipes fit into a token.")
add("ME-052 LUT-15", "lower_a27.LoweredCircuit.trace lower_a27.Trace", "The source gates and paths behind one amplitude, also after gates were joined. The trace gives the amplitude again, and removing a gate that it does not name does not change it. Its size is limited.")
add("MR-022", "lower_a27.lower", "A GHZ state of 500 qubits has exactly two positions with equal probability, and its positions keep all 500 bits. Traced memory stayed under 20 MB.")
add("MR-023", "lower_a27.SeparableState", "Groups of qubits that no gate connects are stored separately: 1,000 numbers for 500 rotated qubits. Probabilities are exact and samples pass a binomial test. The full list is never made.")
# ---- measurements
add("MS-032 MS-035", "tools/matrix_report.py", "Seven kinds of matrices and four kinds of data with sizes, times, memory and exactness next to SciPy. The published report includes the cases in which SciPy is better and what was not measured.")
add("MS-033", "lower_a27.lower lower_a27.SeparableState tools/matrix_report.py", "Four families from 1 to 500 qubits with what is stored, the output asked for and success or refusal. Layers of rotations and CNOT are refused from 20 qubits at the limit used.")
