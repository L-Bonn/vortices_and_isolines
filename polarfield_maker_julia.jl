using Distributed
#addprocs(4)                       # or start Julia with julia -p 4
using Random: shuffle
using JSON
using ProgressMeter
@everywhere using JLD2
@everywhere using NPZ
@everywhere using UnPack





# Process a single frame. `task` is a NamedTuple built on the main process so
# workers don't need to re-read the par file.
@everywhere function process_frame(task)
    @unpack srcfile, dx, outfilefull, frame, overwrite = task

    if isfile(outfilefull) && !overwrite
        println("skipping frame $(frame): $(outfilefull) already exists")
        return nothing
    end

    #println("frame $(frame): $(srcfile)")

    f = jldopen(srcfile, "r")
    @unpack p = f
    close(f)

    npzwrite(outfilefull, p)

    return nothing
end

#path = "/home/liuzo/lustre/LBM_Nematic_SU/polar/test/t/"
#basepath = "/lustre/astro/rsx187/LBM_Nematic_SU/polar/pbcscan_gamma2_bfbenjamin/"
#destpath = "/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/pbcscan_gamma2_bfbenjamin/"

#folder = "pbcscan_gamma2_bfgiomi"
folder = "pbcscan_gamma2_bfbenjamin"
basepath = "/lustre/astro/rsx187/LBM_Nematic_SU/polar/$(folder)/"
destpathfull = "/lustre/astro/rsx187/isolinescalingdata/fullvorticitydata/polar/$(folder)/"


folders = readdir(basepath)

overwrite = true

# Build a flat list of per-frame tasks across all folders (done on the main
# process, since it reads each folder's par file once for dx).
tasks = NamedTuple[]
for name in folders
    println(name)
    path = basepath*name*"/"
    mkpath(destpathfull*name*"/pxpy")
    

    files = sort(readdir(path))
    datafiles = files[1:end-1]
    parfile = files[end]
    nframes = length(datafiles)
    println("n files: $(nframes)")

    pars = jldopen(path * parfile, "r")
    pardict = Dict(k => pars[k] for k in keys(pars))
    close(pars)

    dx = pardict["dx"]

    # Dump every field from the par file to parameters.json for this folder.
    parfile_out = destpathfull*name*"/parameters.json"
    if !(isfile(parfile_out) && !overwrite)
        open(parfile_out, "w") do io
            JSON.print(io, pardict, 4)
        end
    end

    for frame in 1:nframes
        push!(tasks, (
            srcfile = path*datafiles[frame],
            dx = dx,
            outfilefull = destpathfull*name*"/pxpy/frame$(frame).npy",
            frame = frame,
            overwrite = overwrite,
        ))
    end
end

println("total frames: $(length(tasks))")

# Shuffle for load balancing, then process every (folder, frame) in parallel.
# progress_pmap shows a live "Progress: X%|...| n/total" bar.
progress_pmap(process_frame, shuffle(tasks))
