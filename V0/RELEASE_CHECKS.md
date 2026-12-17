# Release checks

- Original recovery kit SHA256 manifest: 4/4 pass.
- Four model source SHA256 values: match the supplied V0 server audit.
- Benchmark client SHA256: matches original scaling script.
- All retained source SHA256 entries: verified with `scripts/restore.sh --verify-only`.
- Release shell scripts: `bash -n` pass.
- Release Python scripts and Python heredocs: AST parse pass.
- Mock Python HTTP launcher: Graph OFF and ON start/readiness/stop pass from an unrelated working directory with spaces in source/model/output paths.
- No obvious private-key/token patterns found in retained source by a limited pattern scan; this is not a full security or licensing audit.

Not tested here: actual SGLang import in the HCU environment, BW1000 inference, Graph capture, model correctness/accuracy, actual benchmark execution, optional Rust or multimodal paths. Confirm on the target server before claiming reproduction.
