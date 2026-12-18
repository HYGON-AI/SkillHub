# HYGON-AI SkillHub

<div align="center">

<img src="assets/banner.gif" alt="HYGON SkillHub: agent skills for HCU, grouped by governed catalog category" width="1200"/>

</div>

Portable [Agent Skills](https://agentskills.io/specification) for [HYGON-AI](https://github.com/HYGON-AI) software, infrastructure, training, inference, operator and general engineering workflows.

The default path is simple: **a skill lives in this repository and ships in one pull request.** Mirroring from a product repository stays available as an explicit opt-in, for teams that want a skill to evolve in the same repository as the code it documents.

## Quick start

After the repository is published, browse or install skills with the standard [`skills` CLI](https://github.com/vercel-labs/skills):

```bash
npx skills add HYGON-AI/SkillHub --list
npx skills add HYGON-AI/SkillHub
```

Install one skill into a specific agent without prompts:

```bash
npx skills add HYGON-AI/SkillHub --skill skillhub-contributor --agent claude-code --yes
```

Pass `--agent` more than once to install into several agents, or `--agent '*'`
for every agent the CLI detects:

```bash
npx skills add HYGON-AI/SkillHub --skill skillhub-contributor \
  --agent claude-code --agent codex --agent cursor --yes
```

The pinned CLI installs into any agent it recognizes -- `claude-code`, `codex`,
`cursor`, `windsurf`, `gemini-cli`, `github-copilot`, `zed`, `trae` and around
seventy others. Run `npx skills add HYGON-AI/SkillHub` without `--agent` to pick
from the agents detected on your machine. Skills in this catalog are portable
and are not written for one agent.

## Add a skill

From the repository root, install the development dependencies once per
checkout using Python 3.11+. On Windows, use `python` in place of `python3` if
needed:

```bash
python3 -m pip install -r requirements-dev.txt
```

Create a branch, then prefer importing an existing self-contained skill directory.
Its `SKILL.md`, references, scripts, assets and bundled license material are
copied without modifying the source. The command asks who will maintain the
SkillHub copy; existing source authorship remains preserved separately. An
existing `agents/openai.yaml` is preserved; when absent, the importer generates
OpenAI/Codex interface metadata from the Skill name and description:

```bash
python3 scripts/contribute.py import ../my-existing-skill
```

Create a skill from scratch only when there is no existing skill directory to
import. The command prompts for the owner, description, category, runtime
requirements and permissions, registers the skill locally, and defaults original
contributions to the repository's Apache-2.0 license:

```bash
python3 scripts/contribute.py new my-skill-name
```

For either path, review the generated Skill Card (lifecycle already defaults to
`published`), then run all local catalog checks with one command:

```bash
python3 scripts/contribute.py check
```

Review the resulting diff, commit with `--signoff`, push your branch and open a
pull request in the browser. The helper never creates branches, commits, pushes
or pull requests. Remote synchronization remains an opt-in advanced path; see
the [quick start](docs/publishing/quickstart.md) and
[CONTRIBUTING.md](CONTRIBUTING.md) for the rules.

## Repository structure

The repository separates candidate content, source registration, published
skills, validation tooling, and generated metadata:

| Path | Purpose |
| --- | --- |
| [`skills/`](skills) | Flat catalog of published skills and their declared companions |
| [`staging/`](staging) | Catalog-owned `SKILL.md.candidate` files that cannot be discovered |
| [`components.d/`](components.d) | One reviewed registration per component, local or remote |
| [`templates/`](templates) | Non-discoverable contribution scaffolds |
| [`assets/`](assets) | Repository-level README media; never skill content |
| [`docs/`](docs) | Architecture, admission and release policy |

Every direct child of `skills/` is one catalog identity. Published skills must
not contain nested `SKILL.md` files or depend on undeclared sibling skills. See the
[normative repository layout](docs/architecture/repository-layout.md) and
[admission policy](docs/governance/admission.md).

## Skill catalog

<!-- catalog:start -->

| Product | Description | Skills |
|---|---|---|
| **SkillHub** | Publicly approved HYGON-AI Agent Skills. | [`hygon-ck-operator-dev`](skills/hygon-ck-operator-dev), [`hygon-hip-baseline-generator`](skills/hygon-hip-baseline-generator), [`hygon-hip-kernel-optimizer`](skills/hygon-hip-kernel-optimizer), [`hygon-tilelang-kernel-optimizer`](skills/hygon-tilelang-kernel-optimizer), [`hygon-triton-baseline-generator`](skills/hygon-triton-baseline-generator), [`hygon-triton-kernel-optimizer`](skills/hygon-triton-kernel-optimizer), [`skillhub-contributor`](skills/skillhub-contributor), [`torch-trace-operator-profiler`](skills/torch-trace-operator-profiler) |

<!-- catalog:end -->

## Skills by category

<!-- categories:start -->

8 skills across 3 categories.

### Developer Tools

| Skill | Product | Description |
|---|---|---|
| [`skillhub-contributor`](skills/skillhub-contributor) | SkillHub | Create, review, and onboard portable Agent Skills into HYGON-AI SkillHub. Use when adding a new SKILL.md to the catalog, registering a local or remote component in components.d, preparing a SkillHub contribution, or diagnosing catalog validation and synchronization failures. |

### Operator Development

| Skill | Product | Description |
|---|---|---|
| [`hygon-ck-operator-dev`](skills/hygon-ck-operator-dev) | SkillHub | 在海光 HCU 上开发、移植、调试和优化 Composable Kernel 算子。适用于 CK Tile 组合、传统 CK Device Operator、MMAC 布局、GEMM 与融合算子、框架扩展、精度回归和性能派发。用户给出参考实现、模型输入或已有 CK 代码并要求落地时使用。纯 Triton 或通用 HIP 任务无需使用。 |
| [`hygon-hip-baseline-generator`](skills/hygon-hip-baseline-generator) | SkillHub | Generate a Hygon HCU HIP/C++ baseline kernel and correctness harness from a Torch, Triton, TileLang, Python, or CUDA/C++ reference plus shape JSON. Handles CUDA-to-HIP/HCU conversion with evidence-backed porting. Use when no benchmark-compatible HIP kernel exists yet — hand the validated baseline to hygon-hip-kernel-optimizer. Install alongside [`hygon-hip-kernel-optimizer`](skills/hygon-hip-kernel-optimizer). |
| [`hygon-hip-kernel-optimizer`](skills/hygon-hip-kernel-optimizer) | SkillHub | Iteratively optimize Hygon HCU HIP/C++ and CK Tile kernels through roofline-guided branch-and-select tuning with hipprof PMC/SQTT profiling, fixed-baseline benchmarking, dccobjdump ISA verification, ablation attribution, local KB evidence, and gfx936/gfx938/gfx92a-aware optimization references. Use when the user asks to optimize a HIP kernel, speed up a Hygon HCU C++ operator, improve a CK Tile kernel, profile a .hip/.cu file, or run iterative kernel tuning with hipprof evidence. |
| [`hygon-tilelang-kernel-optimizer`](skills/hygon-tilelang-kernel-optimizer) | SkillHub | Optimize TileLang kernels on Hygon gfx936 and gfx938 using correctness-first baselines, profiling, roofline analysis, targeted branches, ISA verification and ablation. Covers tile-level and thread-level TileLang, async Global-to-LDS copies, gfx938 MatrixLoad, warp specialization with s_barrier, and inline HIP C. |
| [`hygon-triton-baseline-generator`](skills/hygon-triton-baseline-generator) | SkillHub | Explicit-use-only generator for correctness-first Hygon HCU Python/Triton baseline cases and manifests. Use this skill only when the user's current message explicitly names `hygon-triton-baseline-generator` or `$hygon-triton-baseline-generator`. Do not infer or automatically trigger it from requests involving Triton kernels, Hygon HCU, baseline generation, references, shape hints, benchmarking, profiling, autotuning, performance analysis, or kernel optimization. Install alongside [`hygon-triton-kernel-optimizer`](skills/hygon-triton-kernel-optimizer). |
| [`hygon-triton-kernel-optimizer`](skills/hygon-triton-kernel-optimizer) | SkillHub | Explicit-use-only optimizer for Hygon HCU Python/Triton kernels. Use this skill only when the user's current message explicitly names `hygon-triton-kernel-optimizer` or `$hygon-triton-kernel-optimizer`. Do not infer or automatically trigger it from requests involving Triton kernels, Hygon HCU, config selection, benchmarking, profiling, autotuning, roofline analysis, performance analysis, or kernel optimization. |

### Performance and Profiling

| Skill | Product | Description |
|---|---|---|
| [`torch-trace-operator-profiler`](skills/torch-trace-operator-profiler) | SkillHub | Analyze a torch.profiler Chrome/Perfetto JSON trace to attribute time across Python scopes, ATen operators, GPU kernels, runtime API overhead and memory copies. Use when diagnosing a slow PyTorch operator, custom extension, Triton kernel or submodule from a captured trace. |

<!-- categories:end -->

## How publication works

A local skill, which is the default:

1. The skill is written under `skills/<skill-name>/` in this repository.
2. The helper registers it in `components.d/skillhub.yml` with `local: true`.
3. Admission review checks ownership, licensing, self-containment, trigger boundaries, and runtime permissions; any behavior claims must match available evidence.
4. Validation checks naming, frontmatter, resources, Skill Cards, licenses, secrets, and generated catalog drift.
5. One pull request lands the content, its registration and the regenerated catalog.

A remote component, when a product team opts in:

1. Select a skill and any companion packages from a maintained GitHub repository; see the [external import guide](docs/publishing/external-skills.md).
2. A `components.d/<component>.yml` file records the repository, ref and source path.
3. Synchronization mirrors the registered content and records the resolved commit and digest.
4. The same admission and validation gates apply before the mirror lands.

Catalog maintainers can run:

```bash
python3 scripts/validate_skills.py
python3 scripts/validate_agent_skills_spec.py
python3 scripts/generate_catalog.py --check
python3 scripts/sync_sources.py --check --component <component>
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for both paths.

Catalog-owned unfinished prototypes may use `staging/`; it is not required for
the normal local contribution path. Remote product candidates stay
in their product repositories until admission; `staging/` is not a second
product mirror. A candidate entrypoint is named `SKILL.md.candidate` until its
reviewed promotion into `skills/`, preventing deep-discovery clients from
installing staging content.

## Trust model

The catalog publishes reviewed content; it does not make arbitrary third-party skills trusted. Consumers should still review executable scripts and permissions before installation.

A **local skill** is reviewed here and has no `.skillhub-lock.json` entry or
remote content digest. Its safeguards are Git history, review and DCO sign-off;
protected branches and required checks/CODEOWNERS reviews must be configured
separately on GitHub to enforce the merge policy.

A **remote component** additionally records its repository, ref, and source path
in [`catalog.json`](catalog.json), with synchronized commits and tree digests in
[`.skillhub-lock.json`](.skillhub-lock.json). See
[supply-chain integrity](docs/security/supply-chain.md) for what each mode does
and does not prove.

CLI discovery proves discoverability, not operational correctness. The catalog
requires owner, license, source, lifecycle, and non-empty runtime/permission
information in `skill-card.md`; a link to documented SKILL.md requirements is
allowed. No separate eval dataset or Validation section is required.
The generated `published` value is metadata, not review approval or a release.
The catalog additionally enforces exact remote commit/digest provenance and a
pinned Agent Skills reference-validation pass; neither check alone proves that
a Skill's operational behavior is correct.

## Source attribution

Source repositories remain the source of truth for mirrored skills, including personal and third-party GitHub repositories. The catalog preserves upstream authorship and license terms and records each repository, ref and path in `catalog.json`. Imports require quality checks and maintainer review; inclusion does not imply HYGON authorship or HCU adaptation.

## License

Repository code and catalog-owned skill content are licensed under the [Apache License 2.0](LICENSE) unless stated otherwise. Mirrored skill content remains under its source license, and imported skills must carry a license compatible with public redistribution.
