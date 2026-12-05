# Contributing Guidelines

Thanks for taking the time to contribute to MedEval3D.jl! ❤️

We appreciate your interest in improving this project. Before you start contributing, please take a moment to review the following guidelines.


## Reporting Issues

First off, we assume that you have read the available [documentation](https://juliahealth.org/MedEval3D.jl/dev).

Before you report an issue, it is best to search for existing [issues](https://github.com/JuliaHealth/MedEval3D.jl/issues) that might help you. In case you have found a suitable issue and still need clarification, you can write your question in this issue.

If you then still feel the need to report an issue, we recommend the following:

- Open an [issue](https://github.com/JuliaHealth/MedEval3D.jl/issues/new).
- Provide as much context as you can about what you're running into.
- Provide project and platform versions, depending on what seems relevant.

We will then take care of the issue as soon as possible.


## How to Contribute

- **Implement Code Changes**: Introduce your modifications, ensuring adherence to the [Julia Blue Style Guidelines](https://github.com/invenia/BlueStyle). For new features, include informative comments, docstrings, and consider enriching the documentation with relevant examples.

- **Validate Changes with Tests**: Execute existing tests to verify the compatibility of your alterations with the current functionality. If applicable, incorporate additional tests to validate your new contributions.

- **Undergo Code Review**: Subject your code to review by maintainers, who will provide feedback and may request further adjustments before merging.


## Running the Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

The suite in `test/portable` runs on the CPU. It needs no GPU, no Python and no data file: every input is generated in the test. Expected values are either worked out by hand in a comment or computed by the reference implementations in `test/portable/referenceImplementations.jl`, which are written from the formulas and do not call the package.

Environment variables that change what runs:

| Variable | Values | Effect |
| :--- | :--- | :--- |
| `MEDEVAL3D_TEST_METAL` | `true` (default), `false` | On an Apple Silicon Mac every test that takes a backend (confusion counts, metrics, Mahalanobis distance, losses) runs a second time on Metal when `Metal.functional()` is true. `false` keeps the run on the CPU. CI sets `false`. |
| `MEDEVAL3D_LEGACY_CUDA_TESTS` | `true`, `false` (default) | Also include the test files outside `test/portable`, which test the kernels written for CUDA.jl. They need an NVIDIA GPU, PyCall and MONAI. |

On a machine where `CUDA.functional()` is true the same tests also run on CUDA.

To measure coverage, run `Pkg.test(coverage=true)`. CI uploads the result to Codecov; `codecov.yml` leaves out the files under `src/` that no `include` reaches (playgrounds, benchmarks and earlier versions of kernels), so that they do not count as uncovered lines.

A test that fails must not be marked `@test_broken`, skipped or deleted to make the run green. Find out whether the code or the expectation is wrong and fix that one. A change to a metric needs a test whose expected value does not come from the package itself.

Formatting follows `.JuliaFormatter.toml` (Blue style). Format the files you change; do not reformat the whole code base in a pull request that changes behaviour.


## Building the Documentation

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The site is written to `docs/build/1` (DocumenterVitepress numbers its output directories, and a local build makes only this one). To read it, run `python3 -m http.server -d docs/build/1` and open `http://localhost:8000`. The build runs every `jldoctest` and `@example` block in `docs/src` and stops at the first one that fails, so an example that no longer matches the package breaks the build. To rewrite the expected output of the doctests after an intended change, set `doctest=:fix` in `docs/make.jl` for one run and review the diff.

The site is built with DocumenterVitepress.jl, which runs `npm install` and VitePress with its own copy of Node.js. Three files pin that toolchain: `docs/Project.toml` fixes the DocumenterVitepress version, `docs/package.json` is the `template/package.json` of that version, and `docs/package-lock.json` fixes every npm package. To update, change the version in `docs/Project.toml`, copy `template/package.json` from the new DocumenterVitepress release over `docs/package.json`, delete `docs/package-lock.json` and `docs/node_modules`, write a new lockfile with the npm that DocumenterVitepress ships, and commit the three files together:

```bash
julia --project=docs -e 'using DocumenterVitepress
cd("docs") do
    DocumenterVitepress.node(; adjust_PATH=true, adjust_LIBPATH=true) do _
        run(`$(DocumenterVitepress.npm) install --package-lock-only --ignore-scripts`)
    end
end'
```


## License

By contributing to MedEval3D.jl, you agree that your contributions will be licensed under the [MIT License](https://github.com/JuliaHealth/MedEval3D.jl/blob/master/LICENSE).

Thank you for contributing to MedEval3D.jl! 🌟
