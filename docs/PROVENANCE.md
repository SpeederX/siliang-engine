# Source provenance

Siliang Engine is maintained directly on a fork of llama.cpp. The upstream
source tree, the Siliang engine delta, and the product documentation therefore
share one repository; there is no vendored `llama.cpp/` directory or submodule.

## Repository identity

| Field | Value |
| --- | --- |
| Siliang fork | [`SpeederX/siliang-engine`](https://github.com/SpeederX/siliang-engine) |
| Official upstream | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) |
| Pinned upstream base | `e85e15cf6d810cd1268498c2e5b657bb3ece47bc` |
| Upstream tag at base | `b11188` |
| Base root tree | `cd9cd8e6821229813a9b5a35673e4d1e2f876d56` |

The Siliang branch must descend from that exact upstream commit. Locally,
`origin` points to the Siliang fork and `upstream` points to the official
llama.cpp repository. A CI checkout may omit the convenience `upstream` remote;
the verifier still validates the recorded base object and its ancestry.

## Canonical patch

[`patches/siliang-engine.patch`](../patches/siliang-engine.patch) is the
canonical engine-only delta from the pinned upstream base.

| Identity | Value |
| --- | --- |
| SHA-256 | `8AC241B900F64251C99C8AD8CF122830F71887FE7AFBC6DFDDEC2588E57D9151` |
| Git blob | `08affb200d3dca0cee8f016af9f9cd0b1c324169` |

The patch uses full Git object IDs and LF line endings. It contains exactly
**16,207 insertions and 272 deletions** across 60 paths.

## Engine delta

The v0.1.9 engine boundary covers the shared typed argument and context
configuration, CPU/CUDA backend transfer hooks, the ggml plan-size query, the
CUDA decode tail buffer and deterministic top-k, model-owned expert sources,
the generic K/R/P runtime, the DeepSeek4 FRONT slab, the batch splitter, KV and
recurrent memory replay for layer-major prefill and in-batch checkpoints, the
qwen4exp layer-range graph, graph and server error propagation, the fixed
expert set and streamed miss scheduler, CPU expert fusion, GPU row masking,
incremental L2 commitment, prompt rollback, GGUF array handling, and their
engine tests. Product documentation,
release workflows, PowerShell helpers, and Python product-contract tests are
maintained in the fork but are deliberately excluded from the canonical engine
patch.

| Path | Base Git blob | Siliang Git blob |
| --- | --- | --- |
| `common/arg.cpp` | `63e342776d549b6abaf9c4aef5543a729e6dfd97` | `467edbde545da58d59a048ccb88f3f0b18351e30` |
| `common/common.cpp` | `364688ef466dab454e278e4e7c8f85864e39f432` | `d00b9bc9386e2268bb1dcb69d78c5a8c74aa15e9` |
| `common/common.h` | `9194d3dcb650a37c10dade1f10b7f1430936db9c` | `9c6c965f9c51a36aae00f4b4b6ec76a76178e5c1` |
| `common/speculative.cpp` | `6fdfa4dc33f0514462f8e8d40cdf093a0029a73e` | `2eb9ce9c722052ef40fdc986e4687ac1354473aa` |
| `ggml/include/ggml-alloc.h` | `a7926a21a9a20f37a4b75cf19fbca5d8d88b7779` | `aa704df1748a76cc20242817bf2abe28c50eeb70` |
| `ggml/include/ggml-backend.h` | `cc3f8cd36e3549c4f3ed3d6ad5f6b577af4b837b` | `7a74515c6df84c85157967e882840c50ff19a4cc` |
| `ggml/include/ggml-cpu.h` | `dc6453c6eaa16667f720f987659ad42d03a403a2` | `0a0101b047d6a053b0dbc639feba7d8b076f89da` |
| `ggml/include/ggml-cuda.h` | `1cd81eeaebcdf4abcd46c87ba1a9a46e275aa12b` | `665561b7788bfa9f49c3bec47b13f90904e6e91c` |
| `ggml/include/ggml.h` | `224bdef927ac90bfa07ee39db3247b7bac4f14ec` | `ecf36c344ef1fc7fa5202ad13c53bbeb2897f2d4` |
| `ggml/src/ggml-alloc.c` | `a71838eafc69d1cab66dfb87885690a6e1e464d0` | `7d73bf15df2849ed07b3b370729ffc33874d606e` |
| `ggml/src/ggml-backend.cpp` | `20bf965017e31338f579c1d8d1a64b0ab56c78ee` | `dc10bb66e04e46676e8a2b111f5dc465e8127e41` |
| `ggml/src/ggml-cpu/ggml-cpu-impl.h` | `5dd9ec8e628acad32537e87eccfdeb01c1c1dc46` | `747ca497185a82b1d9960f033e077fb0081f2e94` |
| `ggml/src/ggml-cpu/ggml-cpu.c` | `8bb0ff7bc3366be957dd20aba3fbe0f50dd249d7` | `2a50043c38484b5b6be0839e2c3df7c506fe6dc5` |
| `ggml/src/ggml-cpu/ggml-cpu.cpp` | `1df0f2bb926894eba96beef691ff2bf520ab70b3` | `f7a012436adec139d941dc66b8a3da0e8510ec9c` |
| `ggml/src/ggml-cpu/siliang-moe-ffn.inc` | absent | `ce9d9505ab1a98675c95c9485df32403b8a91e10` |
| `ggml/src/ggml-cpu/siliangem_moe_cache.h` | absent | `2208e7ac8b61d822ccb8b87de1de7755c4f77393` |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `e76ff3128fddd7bf248e16b8469d27c2f441b8e1` | `a93561131bb15bdfed5d354020018d09304669e9` |
| `ggml/src/ggml-cuda/mmvq.cu` | `a85155360a7ba48014bf8a450fc3a35bafd2aa1d` | `2e2c1027e913718570c892bcb0a472476dce7521` |
| `ggml/src/ggml-cuda/top-k.cu` | `c7a0c831788df8547ffd86c8a68e6d53aff61130` | `af47a8172298ca3f0e9746b06b9dd42776d93201` |
| `ggml/src/ggml.c` | `cdc10a75970fe753ea50552158129d411b39d478` | `263b05ee728a7da74ace23c455dac8ec75c5893b` |
| `gguf-py/gguf/gguf_reader.py` | `bf3e083800b01c822989c096f0d875dc750ab022` | `d392ca6780259293f18861154b7496b279038b28` |
| `gguf-py/gguf/gguf_writer.py` | `cf7b367e520ee3af1f3b056c262de93b66318e50` | `cf4ec2eff46b0f647e066a5760f5e32918011e63` |
| `include/llama.h` | `1805ed0559f92a818dfe951b012608ee2be3115c` | `995bafbe902e0ef4f1b48d9957a76fdd3a5b18dc` |
| `src/CMakeLists.txt` | `afdaddc79de81bc03dadee2707e67d2af4b814c0` | `4ff52fe171c6f3f525997cb3156d095792821b14` |
| `src/identity-order.h` | absent | `efdaf4285c6cf02acab2bd550dec5c6571ebe628` |
| `src/llama-batch.cpp` | `89a1f3f37c7b3cce944e4114aa3bbae89f42f109` | `0dd4fec52bcc881db5c6e878ced208b1054fe814` |
| `src/llama-batch.h` | `201d48cce18dd56786162fde75987fd0989b69fd` | `e8eac6aafe48153048fdaf25c3bc92e05b42347d` |
| `src/llama-context.cpp` | `8675f6087336069c43dffff0435002bb4358c6f5` | `43a85a7d393235fce43df3e23063937c2154c68b` |
| `src/llama-context.h` | `b403b099b76fefea6f3d8a4959bb12287b633876` | `b73d7a7865154cd622f8ad956292f5feb1ede981` |
| `src/llama-cparams.h` | `b592de18c79470243ece446cb7db1ca00b0b803b` | `a77463e239e630fa3622de07b158d7c4f60d6a26` |
| `src/llama-graph.cpp` | `0b3bab612375b27b357971287857826dcc8b66e8` | `321fc81e783d904dc271351763dde63ec87928ce` |
| `src/llama-graph.h` | `3daa425bc07bdb2ee9b618124bfa7dfcebc6094f` | `ec0ef82b2ff4ec48193ee24e972d3cc583a7cd07` |
| `src/llama-kv-cache.cpp` | `332d1abe028f23b974e47d9643cdd849afcd75a0` | `f8d0cc47ed67be63587538095c3bd790d9d2fd22` |
| `src/llama-kv-cache.h` | `c4d8699def1216170b3d7d00ba2f8712070ebfcf` | `76f1c7e49149993de7403f1518c403a84e57d9de` |
| `src/llama-memory-hybrid-idx.cpp` | `3972ce9ce29346dc5fb319232a634b01897ec2e0` | `d4a931ca1bce5fc07ebe9af024005b432d398803` |
| `src/llama-memory-hybrid-idx.h` | `705189e7eb5886b3faccefd6e21745aabf0d41fa` | `516fe65c2569c1822426c122964158af017e9862` |
| `src/llama-memory-hybrid.cpp` | `42c7381a9e6fa507c925ba66a35a7e433c4447b8` | `89681ea7cb1f369fc7454b1f27bd7bb523c1d3a1` |
| `src/llama-memory-hybrid.h` | `484eafb749910567b8c50ec36d46bdb678c75426` | `b55d050a5109e086073e88cbe1255de8a2bbad10` |
| `src/llama-memory-recurrent.cpp` | `57919accf09569e129ab35b5b2bd4dab7dbe8a3a` | `412506ca15efada908b7e1a5a7a064213c124635` |
| `src/llama-memory-recurrent.h` | `4abb3f5cf5c09611844dff5361ca36e51ff9c07f` | `cf5ecd27d976fe8164ff2fd2d11a3782771d761d` |
| `src/llama-memory.h` | `db825396645e61c94213ca1e94b78d71d1538d67` | `c68dba585e40599d00f512eaf5d8edb104f0ed03` |
| `src/llama-model-loader.cpp` | `43c396f15af3475e405da8dd73e6a8010ce3d7a5` | `9707a9ada9b7b21cf2fa402554a0df394ab29ad6` |
| `src/llama-model-loader.h` | `9e51d0ce750503788d2236b4892b8fa3e409b478` | `da89930317474ed8a6ad0f103056d9fd09d49786` |
| `src/llama-model.cpp` | `ab5e744b5d1076c2ad9c4700051ae3bdb9edb024` | `371fa9c9750400746f0d02633168194e42ee02a9` |
| `src/llama-model.h` | `a0f9f11423e36699996d1d5f8e56514a0d19b7e8` | `dbc5b6102da3242d25e859cd1c163e3e7cc47a36` |
| `src/llama.cpp` | `ad8e443882ad66e8a68c028f970a0fffd03b92d4` | `42440f6ebedebdd3c8da8eb4651ebf0618772cb9` |
| `src/models/deepseek4.cpp` | `6bf9d34449426504cea436531118eb9b13941f20` | `bf61c024c1cf005a85c9f7e3c8f21c0abb2514b3` |
| `src/models/qwen4exp.cpp` | `f33989de023d377505b0da438f484efb12114410` | `3a53e9bcf7f217726c19341aef676cdac807c7c5` |
| `src/siliang-ds4-front-slab.cpp` | absent | `05636ef8d52cbde133dff107f53bd8c35e05c6da` |
| `src/siliang-ds4-front-slab.h` | absent | `a3c1052be580ed7ceecbd3d64d01350e439a5a74` |
| `src/siliang-expert-source.h` | absent | `72b1d213be6b1d40f687f040e8913e648aeaefd3` |
| `src/siliang-moe-runtime.cpp` | absent | `21a66f95f8fba17786d4931d83f06e1aefdb4a8e` |
| `src/siliang-moe-runtime.h` | absent | `12a9724bf6f9229d71d81e2e34320a28e9b350a3` |
| `tests/CMakeLists.txt` | `9b3a4fcc4bbf6afc77cc8554fa14412722b887b4` | `d6e6bbd16d1fc770e0f5bc5a78a95a8374f130e8` |
| `tests/test-arg-parser.cpp` | `e0907631abd8a89e5b6dbadf10d28b65ed483b9a` | `ea164bfe12351845c9bad0e1e3953daafc834017` |
| `tests/test-llama-archs.cpp` | `5a8a196c1f35f36d46f5793181ef748be2472f5e` | `d4708cbbe6e2e5e2b9dd6e569acc8d2ffcad50dc` |
| `tests/test-recurrent-state-rollback.cpp` | `fdac344d8990ecb995e025d47fb38e8243c09179` | `fbf778532465af0996a100fa01278955f2753b25` |
| `tests/test-siliang-ffn.cpp` | absent | `0bab8294c5278ae06440ee8e26f129877f63b3d6` |
| `tests/test-siliang-prefill.cpp` | absent | `a316e246fd9ca75c4026cdea7af77f98b3c0250f` |
| `tools/server/server-context.cpp` | `e95fb63ab3cca4352f627738edb077ce8413b31f` | `633f378f70bfdc1614d04b88442f2363b3afae80` |

[`source-manifest.json`](source-manifest.json) is the machine-readable record of
these identities. The rest of the llama.cpp tree is inherited through Git from
the pinned base rather than duplicated in a generated 3,321-file manifest.

## Verification

After the Siliang changes are committed, run the strict gate from the repository
root:

```powershell
.\scripts\verify-snapshot.ps1
```

Before the first commit, or while intentionally preparing a provenance update,
use authoring mode:

```powershell
.\scripts\verify-snapshot.ps1 -Authoring
```

Both modes verify the repository identity, upstream base and ancestry, canonical
patch identities and line counts, exact 60-path boundary, base and final Git
blobs, and an isolated application of the patch to the pinned base. Authoring
mode additionally accepts each engine path in its valid pre-commit index state:
the index and `HEAD` may still contain the upstream blob while the worktree must
already contain the final Siliang blob. When an already committed engine path is
being updated, the verifier can also admit its explicitly recorded previous
Siliang blob during authoring. It never stages or commits files.

Strict mode requires the engine paths and provenance artifacts to agree across
`HEAD`, the index, and the worktree. CI checks out full history so the pinned
base object and ancestry remain independently verifiable.

For a separate reconstruction check:

```powershell
git clone https://github.com/ggml-org/llama.cpp.git "<fresh-llama-checkout>"
git -C "<fresh-llama-checkout>" checkout e85e15cf6d810cd1268498c2e5b657bb3ece47bc
git -C "<fresh-llama-checkout>" apply --check "<siliang-root>\patches\siliang-engine.patch"
git -C "<fresh-llama-checkout>" apply "<siliang-root>\patches\siliang-engine.patch"
```

Build outputs, generated binaries, models, caches, and raw runtime logs are not
part of the source manifest.

## CI boundary

Siliang intentionally carries two workflows. `.github/workflows/ci.yaml`
validates the Windows release path plus representative Linux CPU and macOS Metal
builds, and packages Windows CPU/CUDA artifacts for version tags.
`.github/workflows/release.yml` is the publisher. It starts when a CI run for a
`v*` tag push completes successfully, or by manual dispatch for an existing tag.
It does not rebuild: it checks that the tag resolves to the checked-out commit,
downloads that CI run's packaged artifacts, verifies their checksums and
inventory, and publishes them as a prerelease. It replaces an existing release
only if that release is still a draft. These compatibility jobs prove that the Siliang delta does
not silently narrow the upstream build surface; they do not claim that the
Windows-only expert arena is implemented on those platforms. Other upstream
llama.cpp workflows are not carried into the fork because their scheduled,
self-hosted, and upstream-project automation is outside Siliang releases.
