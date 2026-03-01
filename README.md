## GLAD-PIM-MSVfilter — HMMER hmmsearch accelerated with UPMEM DPU (PIM MSV filter)

![](http://img.shields.io/badge/license-BSD-brightgreen.svg)

GLAD-PIM-MSVfilter provides a **DPU-accelerated** variant of HMMER’s `hmmsearch`,
named **`hmmsearch_dpu`**, using a hybrid CPU+DPU execution model. The DPU side
runs a PIM-optimized MSV filter kernel compiled into a DPU binary (**`PIM-MSVfilter`**).

This repository is intended for building and running `hmmsearch_dpu` against
HMM profiles (`.hmm`) and FASTA sequence databases (`.fasta`).

---

### to clone and build `hmmsearch_dpu` from github:

You need to clone this repository, then clone Easel (a required dependency) into
the project directory, then build the host-side binary (`hmmsearch_dpu`) using
the provided Makefile.

% git clone https://github.com/tsyan2021/GLAD-PIM-MSVfilter.git
  % cd GLAD-PIM-MSVfilter
  % git clone https://github.com/EddyRivasLab/easel
  % autoconf
  % ./configure
  % (cd src; make -f Makefile.hmmsearch_dpu -j)

After a successful build, the executable `hmmsearch_dpu` will be created under
`src/`.

---

### to build the DPU binary (PIM MSV filter):

Compile the DPU-side program from `PIM-MSVfilter.c`, specifying the number of
tasklets:
% dpu-upmem-dpurte-clang -DNR_TASKLETS=<tasklets number> -g -O2 -o PIM-MSVfilter PIM-MSVfilter.c

Example:
% cd src
% ./hmmbuild <hmm file> <alignment input>

`<alignment input>` is typically a Stockholm file (`.sto`) or another supported
alignment format.

---

### to run `hmmsearch_dpu`:

**Important:** Place `hmmsearch_dpu` and the DPU binary `PIM-MSVfilter` in the
same directory before running.

Command template:
% ./hmmsearch_dpu --cpu 8 <hmm file> <sequences fasta> > <output>

Notes on `--cpu`:
- `--cpu 0`  : workload is executed entirely on the DPU
- `--cpu >0` : use multiple CPU threads (hybrid CPU+DPU execution)

---

### important tuning notes:

**(1) workload split & DPU count (host-side)**
- In `hmmsearch_dpu.c`, workload split ratio can be adjusted via a `#define ratio`.
- The number of DPUs used is controlled by `dpu_num`.

**(2) switching to a different model**
When switching to a different HMM model, you must manually adjust `N_STATE` in
`PIM-MSVfilter.c`:

- `N_STATE` must be a multiple of **16**
- `N_STATE` must be **>= total HMM states** (the model length `mlen` from `hmmbuild` output)

---
