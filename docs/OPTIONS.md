# Options of the v2 prover and verifier

`ni-prove` and `ni-verify` (`--protocol v2`, the default): every option and environment variable that
changes how they compute, its default, and what it changes. **None of them changes a byte of a
proof, of a statement or of a verdict**; they move memory, disk traffic and time. The proof bytes
are pinned by tests at every setting.

`ni-prove --help` and `ni-verify --help` list the same, with the environment at the end. The
executor (`ni-v2-witness`) and the compiler have low-memory defaults of their own, at the end of
this document, where the generator's options are too.

## Precedence

For each setting: **the option, if given; else its environment variable, if set and not empty; else
the default.** A bad value of a variable is refused before anything is proved (the prover prints
`prover aborted: …` and a JSON line with `"prover": "aborted"`; exit 1).

Every proof's summary line has a key `paths` with the settings it ran with and where each one came
from (`default`, the option, or the variable): `prover`, `lean_j`, `w_store`, `w_scratch`,
`matrices`, `shape`, `gkr_bound`, and the memory limit the automatic GKR bound read.

## The prover (`ni-prove --protocol v2`)

| option | variable | default | what it changes |
|---|---|---|---|
| `--prover lean\|reference` | `BITZ_LEAN=1\|0` | `lean`; `reference` when `--cheat` is given (a notice says so) | `lean`: Π_IOR in bounded memory (one integer pass for `S`, `z` in blocks, the first `J` rounds of the first sum-check as passes over the rows, tables bound in place, the matrices dropped before the openings). `reference`: the reference prover, which holds the row sums and every table; it is the only one that runs a test prover (`--cheat`). |
| `--lean-j J` | `BITZ_LEAN_J=J` | `1` | The lean prover's number of first-sum-check rounds done as passes over the rows, 0 to 8. Refused with the reference prover. |
| `--w-store disk\|memory` | `BITZ_W_STORE=disk\|memory` | `disk` | `disk`: the witness oracle's level 0, Merkle tree and packed vector `t′` are written to a scratch directory during the commitment and read back for the opening; nothing of the commitment stays in memory in between. `memory`: the commitment stays in memory (about `5.9·U` bytes, `U = ℓ/8`). |
| `--w-scratch DIR` | `BITZ_W_SCRATCH=DIR` | the `--out` directory | Where the disk store makes its subdirectory `bitz-w-<pid>-<n>-<ns>`; it is deleted when the opening is done (also when the prover aborts after the commitment). It needs about `6·U` free (projected 103 GB for a 512-token prompt and reply at F47, 189 GB at F63). The `--out` directory is used, not `TMPDIR`, because a container's `TMPDIR` can be a RAM disk. Refused with `--w-store memory`. |
| — | `BITZ_W_KEEP=1` | off | Debug: keep the scratch files. |
| — | `BITZ_W_NOSYNC=1` | off | Leave the flushing of the scratch files to the kernel; by default each file is flushed (`fdatasync`) and its pages are dropped from the page cache as soon as it is written or read. |
| `--matrices auto\|memory\|stream` | — | `auto` | `stream`: the lean prover's five matrix passes read the compact files of a shape record, each pass re-hashed against the record; no CSR is built and no `.bin` matrix file is opened. `memory`: the instance directory's matrix files, held as CSRs. `auto`: `stream` when a record is available (below) and the run can stream; otherwise `memory`, with a one-line notice on stderr. An instance with templates: see below. |
| `--shape S` | — | `<data-dir>/shape` if it has a `shape.json` | The shape directory (or its `shape.json`) made by `ni-v2-shape --instance <dir> --out S`. Given with `--matrices auto`, it means the stream. A record that does not match the instance is refused (it is never skipped). |
| `--gkr-max-log N` | `BITZ_GKR_MAX_LOG=N` | from `--mem-target-gib` | The openings' GKR table bound, log2 of elements. Cannot be given with `--mem-target-gib`. |
| `--mem-target-gib G\|auto\|off` | `BITZ_MEM_TARGET_GIB=G\|auto\|off` | `auto` | The GKR bound from a memory target for the opening's GKR stage (the rule: the largest of `n′`, `n′ − 1`, `n′ − 2` whose modelled stage fits, printed on stderr). `auto`: the target is 0.8 × the memory this process may use (the lowest of the cgroup's `memory.max` or `memory.limit_in_bytes` and `MemTotal`); it only ever lowers the bound below `n′` and is silent when it keeps `n′`. `off`: the bound `n′`. |

**When does `auto` stream?** A record is available when `--shape` is given, or when the directory
`shape` beside the instance (`<data-dir>/shape/shape.json`, for `--data-dir <data-dir> --model
<model>`) exists. One record serves every instance of one set of matrix files (F47, F63, `-h`,
`-a13`), which an export keeps side by side in one data directory. Without `--shape`, the record
beside the instance is used only if the run can stream: an instance directory (not a v1 export with
a class file), the lean prover, no `--s-only`, no `--reference-paths`, no `--cheat`. Otherwise the
notice names the reason and the six matrices are read into memory.

**Why a fallback and not an error.** Without a record, memory mode is the only mode there is; it is
what the crate tests expect. For a 512-token prompt and reply, though, memory mode is projected to
need about 280 GiB against about 100 GiB streamed, so a long run should have a record: pass
`--shape` (or put the record at `<data-dir>/shape`); the notice is the sign that it was not found.

**An instance with templates** (docs/FORMAT.md §14) needs no matrix file and no shape record. The prover looks
at the instance first, and a directory `shape` beside it is ignored.

| `--matrices` | with templates |
|---|---|
| `auto` (default) | Each of the five matrix passes makes the rows from the templates; no matrix is held. The entries of a remainder (`"remainder": "files"`) are read into memory. |
| `memory` | The reference: the templates are expanded into the six matrices, which stay in memory (20 bytes per entry; refused above `2^31` entries). The same proof bytes. |
| `stream`, or `--shape` | Refused: an instance with templates has no shape record. |

`--s-only` works with `auto` and `memory`. `--prover reference`, `--cheat` and `--reference-paths` are refused, and
so is `ni-tamper`. The summary's key `matrices` has `"mode": "templates"` and, per pass, the rows, the entries and
the seconds.

**The old paths, all at once:** `--prover reference --w-store memory --matrices memory
--mem-target-gib off` (or `BITZ_LEAN=0 BITZ_W_STORE=memory BITZ_MEM_TARGET_GIB=off`, and no
`--shape`). This is the reference prover, byte for byte.

### Other variables the prover reads

| variable | default | what it changes |
|---|---|---|
| `SPAIN_STREAM_BATCH_MIB=N` | 16 | Streamed matrices: the compact-file reader's batch in MiB. |
| `SPAIN_STREAM_KEEP_CACHE=1` | off | Streamed matrices: keep the compact files' pages in the page cache (by default they are dropped after each batch). |
| `BITZ_TIMING=1` | off | Per-stage seconds in the summary (`bitz_timing`, `prep_timing`). |
| `BITZ_HUGE=0` | on | Turns off the one re-exec with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` and BitZ's 2 MB pages for its own tables. |
| `GLIBC_TUNABLES` | — | If set, left as it is (no re-exec). |
| `RAYON_NUM_THREADS=N` | one per CPU | Worker threads. |
| `V5_PROFILE` | off | A timing line per hot path on stderr. |
| `SPAIN_SERIAL_MATMUL` | off | v1 only (the executor): matrix products on one thread. |

Under `--protocol v1` the options of this section are refused, and the v1 prover reads
`BITZ_GKR_MAX_LOG` and `BITZ_MEM_TARGET_GIB` with the library's default (`n′`).

## The verifier (`ni-verify --protocol v2`)

| option | variable | default | what it changes |
|---|---|---|---|
| `--matrices auto\|memory\|stream` | — | `auto` | `stream`: the instance directory's descriptors, the shape record for item 1 and the matrix checks, and the compact files streamed once per proof to evaluate the six `M̃_i(α, β)`. `memory`: the instance directory's matrix files held as CSRs. `auto`: `stream` when a record is available (`--shape`, or `<data-dir>/shape/shape.json` for an instance directory without `--prompt` and `--reference-paths`), else `memory` with a notice. An instance with templates: see below. |
| `--shape S` | — | `<data-dir>/shape` if it has a `shape.json` | As for the prover. |
| `--report-values` | — | off | Adds the six `M̃_i(α, β)` and `q` to the JSON line. |
| — | `BITZ_VERIFY_LEAN=0\|1\|compare` | `1` (unset or empty) | The BitZ openings' verifier: `1` without the three vectors of `2^{n′}` elements, `0` the reference verifier that builds them, `compare` both with every value compared (tests only: it costs the old verifier's memory, about `3·U` per opening; a deployment must never set it). |

The verifier also reads `SPAIN_STREAM_BATCH_MIB`, `SPAIN_STREAM_KEEP_CACHE`, `BITZ_HUGE` (2 MB pages
for BitZ's tables), `RAYON_NUM_THREADS` and `V5_PROFILE`, as above.

**An instance with templates** (docs/FORMAT.md §14):

| `--matrices` | with templates |
|---|---|
| `auto` (default) | The templates are evaluated in closed form, and no matrix is held or written out. With `"remainder": "none"` no matrix file is opened. The JSON line has `"matrices": "templates"`. |
| `memory` | The same evaluation of the templates, for an instance whose remainder is in files. Refused with `"remainder": "none"`: there is no matrix file. |
| `stream`, or `--shape` | Refused: an instance with templates has no shape record. |

`--reference-paths` acts on the remainder only; the templates have one evaluation.

**The old verifier:** `--matrices memory` and `BITZ_VERIFY_LEAN=0`.

## The executor (`ni-v2-witness`)

| option | variable | default | what it changes |
|---|---|---|---|
| `--executor lean\|reference` | `BITZ_EXEC_LEAN=1\|0` | `lean` (unset or empty) | `lean`: each tensor is freed after its last reader, each listed value is rounded and placed in `f` as it is produced, the witness map is read by slices and `witness.bin` is written through a buffer (32 + 32: 3.5 GiB against 10.5). `reference`: the reference executor, which keeps every tensor until the run ends. `witness.bin`, `statement.bin`, the exit code and the report (but its wall times and the lean path's key `executor_lean`) are the same byte for byte. Any other value of the variable is refused (exit 1, nothing written). |

An `exec.json` of version 2 (the generator's) needs no witness map with `lean`; `reference` reads
`witness_map.bin` in both versions (`--map-file`, below).

`ni-v2-witness --help` lists the same. The executor also reads `SPAIN_SERIAL_MATMUL` (matrix products
on one thread) and `RAYON_NUM_THREADS`.

## The generator (`python3 -m script.generate`, in `circuit/`)

Writes everything a GPT-2 proof needs, from the model's sizes: the instance with its constraints as
templates (docs/FORMAT.md §14) and the executor's inputs. It writes no matrix file, so nothing has to be
made with `ni-v2-shape`. The compiler (below) stays the other way to make an instance. **The two give
different statements of the same computation,** with different digests and proofs.

| option | default | what it does |
|---|---|---|
| `--out DIR` | required | A new directory. It gets `DIR/F<F_x>/instance.json` for each parameter set, and `DIR/exec/` with `primary_model.onnx` and `exec.json`. |
| `--theta-store STORE` | required | The weight store that `theta-commit` made. `instance.json` holds the path of its `cm.json`. |
| `--prompt 796,…` | required | The prompt's token ids. |
| `--reply-len N` | required | The length of the reply. Prompt and reply together: a power of two from 2 to 1,024. |
| `--margin-t 47:T,63:T` | `47:2^-12,63:2^-13` | The parameter sets to write, each with its margin threshold `T`. |
| `--onnx FILE` | one of these three | GPT-2's ONNX graph of any length (`tools/convert_gpt2.py make 1`): the executor's model is made from it, with about 8 to 9 GB of memory in about 30 s. |
| `--graph-from DIR/exec` | | Links the finished model of an earlier run with the same two lengths and the same store. The model does not depend on the prompt. |
| `--no-model` | | Writes `instance.json` alone, without `DIR/exec/`: all the verifier needs. No weights are read: of the store, `cm.json` is enough. The file has the same bytes with and without the option. |
| `--map-file` | off | Also writes `exec/witness_map.bin`, which only `--executor reference` needs: 8 bytes per value, 22 GB at 1,024 tokens. |

From the files of the smoke test (docs/BUILD.md §5; `$W` its work directory, absolute), one token of prompt and
one of reply. `python` is docs/BUILD.md's:

```sh
cd circuit && python -m script.generate --out $W/gen --theta-store $W/theta --prompt 796 --reply-len 1 \
    --onnx $W/onnx/gpt2-v6-1x1.onnx; cd ..
target/release/ni-v2-witness --exec $W/gen/exec --out $W/gen/F47 --reply 198
target/release/ni-prove --data-dir $W/gen --model F47 --out $W/gen-proof
target/release/ni-verify --data-dir $W/gen --model F47 --in $W/gen-proof
```

The verifier accepts, and `md5sum $W/gen-proof/proof.bin` gives `60a1118d48ecae6a7f518f83801bb821` (909707 bytes) if the
store's `cm` is docs/BUILD.md's.

## The reply (`python3 -m script.reply`, in `circuit/`)

Writes GPT-2's greedy reply to a prompt, as the `--reply` of `ni-v2-witness` takes it: the token ids,
comma-separated, on one line. It runs the weights that `cm` denotes in float64, one token at a time.
**No proof rests on it:** the executor runs the model again in binary128, and refuses a reply that is
not the committed argmax by at least `T`.

| option | default | what it does |
|---|---|---|
| `--theta-store STORE` | required | The weight store that `theta-commit` made. |
| `--prompt 796,…` | required | The prompt's token ids. |
| `--reply-len N` | required | The length of the reply. Prompt and reply together: at most 1,024. An end-of-text token does not stop it. |

## The compiler (`python3 -m script.serialize <model> --protocol-v2`)

| option | default | what it changes |
|---|---|---|
| `--lean` / `--no-lean` | `--lean` | `--lean`: a node's rows go to the stage every 2^18 rows, a node's output is dropped after its last reader, the six matrices are written one at a time from the stage in chunks, the `W` layout is checked segment by segment and the witness map is written in chunks (32 + 32: 9.4 GiB against 23.3). `--no-lean`: the reference compiler, which holds every row and node output until the export. Every file the compiler writes is the same byte for byte (the matrices, `instance.json`, `exec/`, `diag/`, `compile.json` but its timings). |

The compiler leaves its stage directory (`<out>/stage`, or `--stage DIR`; projected about 168 GB
for a 512-token prompt and reply) in place; whoever runs it deletes it once the compile has
finished.

## Library callers

The defaults above are the binaries'. A library caller that sets nothing (the crate tests,
`v1-bench`, `b34-bench`) keeps the library's defaults: the reference prover unless `BITZ_LEAN=1`,
the commitment in memory unless `BITZ_W_STORE=disk` (scratch directory `BITZ_W_SCRATCH`, else the
system's temporary directory), the GKR bound `n′` unless `BITZ_GKR_MAX_LOG` or
`BITZ_MEM_TARGET_GIB`. `ni-prove` sets its resolved choices once per process
(`lean::set_process`, `typed::scratch::set_process`, `gkr::set_process_bound`), before anything is
proved.
