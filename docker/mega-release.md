# NVIDIA megakernel versions in Docker images

## Branch `agentx/glm54-gb300-campaign` (GLM-5.4 AgentX, GB300)

This branch builds the GLM-5.4 GB300 Dynamo+SGLang AgentX image with
`.github/workflows/release-agentx-image.yml` (CUDA 13.4, `docker/Dockerfile`,
target `framework_final`). It pins what the submitted configurations were measured with:

- **sgl-nvidia-mega:** commit `6f09c3a9ad09e8927717842a896f3831092795c7` of branch
  `agentx/glm54-gb300-campaign`, hardcoded in the `mega_source_1` stage
  (`GLM54_AGENTX_MEGA_REPO` / `GLM54_AGENTX_MEGA_COMMIT`) and in
  `docker/mega-release-ref.txt`; `SGL_NVIDIA_MEGA_REF` is ignored.
- **sgl-deep-gemm:** DeepGEMM `v0.3.0` plus `docker/patches/deep_gemm_glm54/*.patch`,
  built from source as `0.3.0+glm54.agentx` over the 0.3.0 wheel.
- **ai-dynamo / ai-dynamo-runtime** `1.9.0.dev20261214`, **nixl / nixl-cu13** `1.6.0`
  (`DYNAMO_VERSION`, `NIXL_VERSION`), instead of the latest prerelease.

Nightly/development image builds resolve the current Mega `main` commit at build
time. Official release builds read the full Mega SHA in
`docker/mega-release-ref.txt` from the corresponding SGLang release tag. Both
architectures receive the same resolved SGLang and Mega revisions.

## Preparing a release

1. Choose a Mega commit and put its full 40-character SHA in
   `docker/mega-release-ref.txt` on the SGLang release branch.
2. Build and validate that SGLang/Mega combination before tagging the release.
   For a local build, pass
   `--build-arg SGL_NVIDIA_MEGA_REF="$(cat docker/mega-release-ref.txt)"` together
   with the usual Docker build arguments.
3. Commit the pin before creating the SGLang release tag. The initial pin retains
   the revision previously hardcoded in the Dockerfiles; it does not replace
   validation for a new SGLang release.

The release workflow checks out `refs/tags/v<version>`, including on manual runs,
and reads the pin from that checkout. Rebuilding the same tag therefore selects
the same Mega commit even after Mega `main` or the pin on SGLang `main` changes.
A missing or malformed pin fails the workflow; it never falls back to `main`.
Older tags without the pin file cannot be built through this release-pin path.

Direct Docker builds select Mega in this order: an explicitly supplied
`SGL_NVIDIA_MEGA_REF`, the legacy `SGL_NVIDIA_MEGA_COMMIT` argument if nonempty,
then `main`. Existing scripts that pass `SGL_NVIDIA_MEGA_COMMIT` keep their pin;
new scripts should use `SGL_NVIDIA_MEGA_REF`. The selected Mega revision is logged
and saved in `/sgl-workspace/sgl-nvidia-mega.commit` inside the image. This fixes
Mega source selection; it does not make all other image dependencies reproducible.
