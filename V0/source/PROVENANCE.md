# V0 source provenance

Source: user-supplied `SENSENOVA_BW1000_RESTORE_KIT.tar.gz`, inner archive `sglang_python_nhd.tar.gz`.
Original inner archive SHA256: `458970f29e828eee22cfbb9d0b4aa4a004bf8398bc9959cc792d2f026fed439f`.

The original recovery kit's four checksums were verified. The four model files below match the server audit manifest byte-for-byte. The benchmark client matches the SHA256 pinned in the original scaling script.

| File (relative to `python/sglang/`) | SHA256 |
|---|---|
| `srt/models/sensenova_loop.py` | `0e35fed31cb77c80b0d291f43fe0a6cf4510b986ccd21276f49000cf549f7793` |
| `srt/models/qwen3_5.py` | `f5f98aa96ae76253a5488445fc25a8a6f175fc562a108b05add89d218c30c7cb` |
| `srt/models/qwen3_5_text.py` | `b5e41ae9d90a3b0cef80a644335da66d385403bc5bd64eeb1d391a148bd3a8fc` |
| `srt/models/qwen3_5_mtp.py` | `5e4b5c31f890bcb43509d75569a51d543d8cfb9d553310b95ee5fd73ee1fefd3` |
| `benchmark/serving.py` | `0d65ec5e4490eaf5bc999cd11f045688b05ff6a040b6fabc4e5e60faf134e574` |

The release contains 4261 original active files, unmodified. `EXCLUDED_FILES.txt` lists 23 historical backup files and three optional compiled Rust extensions excluded from the public-source candidate. `SHA256SUMS.txt` covers all retained original files. The original kit is not included a second time.

This is a Python source snapshot, not an installable wheel or a complete DTK/container distribution. The original source directory was not a Git checkout according to the audit; no exact upstream commit or full upstream diff can be asserted. The recovery archive has no top-level project LICENSE/NOTICE. Existing file-level notices and nested licenses are retained; before publishing, obtain the corresponding upstream license/notice files and verify permission to redistribute HCU/vendor modifications and all included third-party components. The release does not grant new rights.

Two dormant diagnostic branches retain the original absolute log path in the source to preserve file hashes. The launcher unsets their enabling environment variables. Do not enable these diagnostics for baseline runs. Optional Rust extensions are omitted; the launcher selects the Python HTTP path and disables Rust builds. If the actual runtime requires an extension, supply the compatible authorized component separately from the original environment. Multimodal/Rust/gRPC paths are not validated here.
