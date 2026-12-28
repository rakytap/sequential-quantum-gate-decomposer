This snapshot refreshes all 118 previously completed OSR cases (3q and 4q), reusing their audited A2A circuits and saved permutation libraries. The 36 incomplete cases retain their recorded statuses. Counts never increase relative to the archived OSR results. The original 28 October snapshot remains unchanged in Git history and `results_archive_20261028/`.

Paired CNOT comparisons with BQSKit:

- A2A (unchanged): 61 wins, 23 ties, 1 loss.
- Routing: 83 wins, 2 ties, 0 losses.
- Final: 84 wins, 11 ties, 2 losses.

See [comparison.tex](comparison.tex), [routing-replay.csv](routing-replay.csv), and [routing-replay-summary.json](routing-replay-summary.json). The routed and final columns retain their respective best verified candidates. Candidate audits bind improved raw routes to their own final outputs when an older complete pipeline wins.

Each completed OSR entry in `results.json` records `final_qasm_layout` for the file named by `output_file`. Its `initial_mapping` and `final_mapping` arrays are zero-based. Entry `q` gives the physical QASM wire holding input qubit `q` at that boundary. An output produced without a routing stage has identity mappings. The layout also records the SHA-256 of the QASM bytes. `rewrite_audit` identifies the canonical audit used to recover the layout. The `routing_replay.raw_initial_mapping` and `raw_final_mapping` fields describe the replay candidate, which can differ from the selected final output.

The original snapshot at [`67b60e27ef`](https://github.com/rakytap/sequential-quantum-gate-decomposer/tree/67b60e27ef68ab967155a16b793d2f9e08b29dc6/benchmarks/partitioning/results_archive_20261111) stored these layouts in the canonical audits. The four OSR result indexes now expose them directly. The manifest reflects the updated JSON hashes. All QASM and audit hashes are identical to the original snapshot.

Times are cumulative optimization costs: the original complete experiment plus measured routing/final extensions and conservative charges for interrupted final passes. They include host stalls and recovery delay. They are not fresh-run timings or a controlled speed comparison. Original wall/audit measurements remain in `routing_replay.original_timing`; new wall/audit totals are not claimed.

Verify the small result files from the Git revision containing this snapshot:

```bash
python benchmarks/partitioning/archive_results.py verify \
  --manifest benchmarks/partitioning/results_archive_20261111/manifest.json
```

Git contains the QASM files, result indexes, and recorded audit summaries. The full gzip rewrite audits and the saved synthesis catalogs were packaged separately in nine tar files, with hashes and paths in [manifest.json](manifest.json) and [SHA256SUMS](SHA256SUMS). Public replay requires those assets on release `benchmark-results-20261111`. Each tar is below GitHub's 2 GiB asset limit.

After the release assets have been uploaded, download and verify them from a checkout containing this snapshot:

```bash
gh release download benchmark-results-20261111 --repo rakytap/sequential-quantum-gate-decomposer \
  --dir /tmp/benchmark-results-20261111 --pattern '*.tar' --pattern SHA256SUMS
(cd /tmp/benchmark-results-20261111 && sha256sum --check SHA256SUMS)
for asset in /tmp/benchmark-results-20261111/*.tar; do
  tar -xf "$asset" -C .
done
python benchmarks/partitioning/archive_results.py verify --include-evidence \
  --manifest benchmarks/partitioning/results_archive_20261111/manifest.json
```

The checksum command checks artifact integrity. To replay a circuit's rewrite audit, run this from the repository root with SQUANDER built and the evidence extracted:

```python
import json
from pathlib import Path
from squander.decomposition.qgd_Wide_Circuit_Optimization import verify_rewrite_audit

folder = Path("benchmarks/partitioning/IBMEagle_results_3qbit_TreeSearch")
entry = json.loads((folder / "results.json").read_text())["tof_3.qasm"]
audit = entry["rewrite_audit"]
print(verify_rewrite_audit(audit["file"], expected_sha256=audit["sha256"]))
```
