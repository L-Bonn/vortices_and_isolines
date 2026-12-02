using Distributed
#addprocs(4)                       # or start Julia with julia -p 4
using Random: shuffle
using JSON
using ProgressMeter
@everywhere using JLD2
@everywhere using NPZ
@everywhere using UnPack
@everywhere using JSON
@everywhere using Statistics       # get_defects_polarandnem uses `mean`
@everywhere include("/lustre/hpc/astro/rsx187/juliahelpers.jl")


# Process a single frame. `task` is a NamedTuple built on the main process so
# workers don't need to re-read the par file.
@everywhere function process_frame(task)
    @unpack srcfile, outfile_npy, outfile_json, frame, rad, overwrite = task

    if isfile(outfile_npy) && isfile(outfile_json) && !overwrite
        println("skipping frame $(frame): $(outfile_npy) already exists")
        return nothing
    end

    #println("frame $(frame): $(srcfile)")

    f = jldopen(srcfile, "r")
    @unpack p = f
    close(f)

    defects = defectlist(p[:, :, 1], p[:, :, 2]; rad=rad)

    # npy: (Ndefects, 4) matrix with columns [x, y, charge, angle];
    # angle = NaN for integer (polar) defects.
    arr = Array{Float64}(undef, length(defects), 4)
    for (i, d) in enumerate(defects)
        arr[i, 1] = d.pos[1]
        arr[i, 2] = d.pos[2]
        arr[i, 3] = d.charge
        arr[i, 4] = ismissing(d.angle) ? NaN : d.angle
    end
    npzwrite(outfile_npy, arr)

    # json: list of {pos, charge, angle}; angle = null for polar defects.
    jdefects = [Dict("pos" => [d.pos[1], d.pos[2]],
                     "charge" => d.charge,
                     "angle" => ismissing(d.angle) ? nothing : d.angle)
                for d in defects]
    open(outfile_json, "w") do io
        JSON.print(io, jdefects)
    end

    return nothing
end

#path = "/home/liuzo/lustre/LBM_Nematic_SU/polar/test/t/"
#basepath = "/lustre/astro/rsx187/LBM_Nematic_SU/polar/pbcscan_gamma2_bfbenjamin/"
#destpath = "/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/pbcscan_gamma2_bfbenjamin/"

#folder = "pbcscan_gamma2_bfgiomi"
folder = "pbcscan_gamma2_bfbenjamin"
folder = "pbcscan_gamma2_bfbenjamin_highres"
folder = "pbcscan_gamma2_bfbenjamin_KQ0"
#folder = "pbcscan_gamma2_bfbenjamin_proper"
basepath = "/lustre/astro/rsx187/LBM_Nematic_SU/polar/$(folder)/"
destpath = "/lustre/astro/rsx187/isolinescalingdata/defect_numbers/polar/$(folder)/"

folders = readdir(basepath)

overwrite = true
rad = 1

# Build a flat list of per-frame tasks across all folders (done on the main
# process, since it reads each folder's par file once for dx).
tasks = NamedTuple[]
for name in folders
    println(name)
    path = basepath*name*"/"
    mkpath(destpath*name*"/defects")

    files = sort(readdir(path))
    datafiles = files[1:end-1]
    parfile = files[end]
    nframes = length(datafiles)
    println("n files: $(nframes)")

    pars = jldopen(path * parfile, "r")
    pardict = Dict(k => pars[k] for k in keys(pars))
    close(pars)

    # Dump every field from the par file to parameters.json for this folder.
    parfile_out = destpath*name*"/parameters.json"
    if !(isfile(parfile_out) && !overwrite)
        open(parfile_out, "w") do io
            JSON.print(io, pardict, 4)
        end
    end

    for frame in 1:nframes
        push!(tasks, (
            srcfile = path*datafiles[frame],
            outfile_npy = destpath*name*"/defects/frame$(frame).npy",
            outfile_json = destpath*name*"/defects/frame$(frame).json",
            frame = frame,
            rad = rad,
            overwrite = overwrite,
        ))
    end
end

println("total frames: $(length(tasks))")

# Shuffle for load balancing, then process every (folder, frame) in parallel.
# progress_pmap shows a live "Progress: X%|...| n/total" bar.
progress_pmap(process_frame, shuffle(tasks))
