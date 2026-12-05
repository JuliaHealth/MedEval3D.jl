using Documenter, DocumenterVitepress
using MedEval3D

# `using` statements shared by every doctest
DocMeta.setdocmeta!(MedEval3D, :DocTestSetup,
    :(using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions); recursive=true)

makedocs(;
    sitename="MedEval3D.jl",
    authors="Jakub Mitura and contributors",
    modules=[MedEval3D],
    # source links point to the JuliaHealth repository, also when a fork is built
    repo=Documenter.Remotes.GitHub("JuliaHealth", "MedEval3D.jl"),
    format=DocumenterVitepress.MarkdownVitepress(;
        repo="github.com/JuliaHealth/MedEval3D.jl",
        devbranch="master",
        devurl="dev",
    ),
    # No `warnonly`: a failing doctest, an `@example` block that throws, a broken
    # cross-reference or an exported docstring missing from the reference stops the build.
    doctest=true,
    checkdocs=:exported,
    pages=[
        "Home" => "index.md",
        "Tutorial" => [
            "Score a segmentation" => "tutorials/first_evaluation.md",
        ],
        "How-to guides" => [
            "Choose the metrics to compute" => "howto/select_metrics.md",
            "Score every label of a multi-class mask" => "howto/multiple_labels.md",
            "Score a probability map" => "howto/probability_maps.md",
            "Handle empty masks" => "howto/empty_masks.md",
            "Score masks that carry spatial metadata" => "howto/spatial_metadata.md",
            "Use the loss functions" => "howto/losses.md",
            "Run on a GPU" => "howto/gpu.md",
        ],
        "Reference" => [
            "Public API" => "reference/api.md",
            "Internals" => "reference/internals.md",
        ],
        "Explanation" => [
            "What each metric measures" => "explanation/metrics.md",
            "How the computation is organised" => "explanation/design.md",
        ],
    ],
)

DocumenterVitepress.deploydocs(;
    repo="github.com/JuliaHealth/MedEval3D.jl",
    target=joinpath(@__DIR__, "build"),
    branch="gh-pages",
    devbranch="master",
    push_preview=true,
)
