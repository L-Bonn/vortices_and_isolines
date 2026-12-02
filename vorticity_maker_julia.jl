using Distributed
#addprocs(4)                       # or start Julia with julia -p 4
using Random: shuffle
using JSON
using ProgressMeter
@everywhere using JLD2
@everywhere using NPZ
@everywhere using UnPack


@everywhere function comp_∇(A, dx)
    Nx, Ny = size(A)
    ∇A = zeros(Nx, Ny, 2)

    for j in 1:Ny, i in 1:Nx
        im = mod(i-2, Nx) + 1
        ip = mod(i,   Nx) + 1
        jm = mod(j-2, Ny) + 1
        jp = mod(j,   Ny) + 1

        ∇A[i,j,1] = (4*A[ip,j] - 4*A[im,j] + A[ip,jp] - A[im,jm] -
                     A[im,jp] + A[ip,jm]) / (12*dx)

        ∇A[i,j,2] = (4*A[i,jp] - 4*A[i,jm] + A[ip,jp] - A[im,jm] +
                     A[im,jp] - A[ip,jm]) / (12*dx)
    end

    return ∇A
end

@everywhere function get_vorticity(velocity, dx)
    vx = velocity[:, :, 1]
    vy = velocity[:, :, 2]
    gradvx = comp_∇(vx, dx)
    dxvx = gradvx[1:end, 1:end, 1]
    dyvx = gradvx[1:end, 1:end, 2]
    gradvy = comp_∇(vy, dx)
    dxvy = gradvy[1:end, 1:end, 1]
    dyvy = gradvy[1:end, 1:end, 2]

    Ωxy = (dxvy - dyvx)*0.5
    return Ωxy
end

# Process a single frame. `task` is a NamedTuple built on the main process so
# workers don't need to re-read the par file.
@everywhere function process_frame(task)
    @unpack srcfile, dx, outfile, outfilefull, frame, overwrite, full = task

    if isfile(outfile) && !overwrite
        println("skipping frame $(frame): $(outfile) already exists")
        return nothing
    end

    #println("frame $(frame): $(srcfile)")

    f = jldopen(srcfile, "r")
    @unpack velocity = f
    close(f)

    vort = get_vorticity(velocity, dx)
    vortbin = vort.>0
    npzwrite(outfile, vortbin)

    if full # bear in mind, if the binary is already there this won't be called
        #outfilefull = task["outfilefull"]
        npzwrite(outfilefull, vort)
    end
    return nothing
end

#path = "/home/liuzo/lustre/LBM_Nematic_SU/polar/test/t/"
#basepath = "/lustre/astro/rsx187/LBM_Nematic_SU/polar/pbcscan_gamma2_bfbenjamin/"
#destpath = "/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/pbcscan_gamma2_bfbenjamin/"

#folder = "pbcscan_gamma2_bfgiomi"
folder = "pbcscan_gamma2_bfbenjamin"
folder = "pbcscan_gamma2_bfbenjamin_highres"
folder = length(ARGS) > 0 ? ARGS[1] : folder # family can be given on the command line
basepath = "/lustre/astro/rsx187/LBM_Nematic_SU/polar/$(folder)/"
destpath = "/lustre/astro/rsx187/isolinescalingdata/vorticitydata/polar/$(folder)/"
destpathfull = "/lustre/astro/rsx187/isolinescalingdata/fullvorticitydata/polar/$(folder)/"


folders = readdir(basepath)

overwrite = false
full = true

# Build a flat list of per-frame tasks across all folders (done on the main
# process, since it reads each folder's par file once for dx).
tasks = NamedTuple[]
for name in folders
    println(name)
    path = basepath*name*"/"
    mkpath(destpath*name*"/vorticity")
    if full
        mkpath(destpathfull*name*"/vorticity")
    end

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
    parfile_out = destpath*name*"/parameters.json"
    if !(isfile(parfile_out) && !overwrite)
        open(parfile_out, "w") do io
            JSON.print(io, pardict, 4)
        end
    end

    for frame in 1:nframes
        push!(tasks, (
            srcfile = path*datafiles[frame],
            dx = dx,
            outfile = destpath*name*"/vorticity/frame$(frame).npy",
            outfilefull = destpathfull*name*"/vorticity/frame$(frame).npy",
            frame = frame,
            overwrite = overwrite,
            full=full,
        ))
    end
end

println("total frames: $(length(tasks))")

# Shuffle for load balancing, then process every (folder, frame) in parallel.
# progress_pmap shows a live "Progress: X%|...| n/total" bar.
progress_pmap(process_frame, shuffle(tasks))
