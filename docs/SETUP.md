# Setup

## 1. Model only (any OS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## 2. Get Cerebras SDK access

The kernel SDK (the `cslc` compiler, the `cs_python` host runtime and the
fabric simulator) is **not** the same as the `cerebras_cloud_sdk` pip package.
That package is only an inference API client.

1. Go to the Cerebras developer page (https://www.cerebras.net/developers/)
   and use **Request access** for the SDK.
2. Use your university email and describe the project in a sentence or two,
   for example: "Distributed GEMV/GEMM/softmax kernels in CSL with
   design-space exploration and performance modelling, for coursework and
   research."
3. Approval is manual and can take a while. Until then, everything under
   `wsekit/` works without the SDK.

Optional, later: to run on real CS-2/CS-3 systems, researchers can apply for
allocations on PSC Neocortex or the ALCF AI Testbed. You don't need either
for this project.

## 3. Install the SDK (x86-64 Linux)

The SDK comes as a container image plus wrapper scripts for `cslc`,
`cs_python` and `sdk_debug_shell`. Follow the install guide that comes with
your SDK release. In outline:

```bash
# after unpacking the SDK tarball
export PATH=/path/to/sdk:$PATH
cslc --help
cs_python -c "import cerebras.sdk.runtime.sdkruntimepybind"
```

The wrappers need Singularity/Apptainer, which most university HPC clusters
already provide.

### Where to run it

| Machine | Recommendation |
|---|---|
| University x86 Linux server / HPC login or compute node | **Best.** Native x86 with Apptainer usually preinstalled. Run sweeps as batch jobs. |
| Intel MacBook | Use an Ubuntu 22.04 VM (UTM, VirtualBox, or Lima with the `vz` backend). |
| Apple-silicon (M-series) MacBook | Possible through Lima + QEMU x86 emulation, but slow. Use it to edit code, and run the simulator on an x86 machine. |

Lima on Apple silicon, if you must:

```bash
brew install lima qemu
limactl start --name=cs --arch=x86_64 --cpus=6 --memory=16 template://ubuntu-lts
limactl shell cs
# inside the VM: install apptainer, then the SDK
```

Suggested resources: 8 cores, 16–32 GB RAM, 40 GB disk. These are rough
guidelines, not official requirements. Simulation time grows with the
fabric size, so keep simulated meshes small (up to about 8x8) and use the
model for larger ones.

## 4. Smoke test

```bash
cd csl/gemv && ./commands.sh 2 2 8 8
```

Expected: `SUCCESS ... cycles=<n>`. If compilation fails, start with the
version-sensitive lines listed in docs/ROADMAP.md under "Known SDK-version
risks".
