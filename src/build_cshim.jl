function _detect_amrex_config(amrex_inc::String)
    for fname in ("AMReX_Config_3D.H", "AMReX_Config.H")
        p = joinpath(amrex_inc, fname)
        isfile(p) || continue
        txt = read(p, String)
        return (
            use_cuda = occursin(r"#\s*define\s+AMREX_USE_CUDA\b", txt),
            use_omp = occursin(r"#\s*define\s+AMREX_USE_OMP\b", txt),
            use_mpi = occursin(r"#\s*define\s+AMREX_USE_MPI\b", txt),
            use_gpu_rdc = occursin(r"#\s*define\s+AMREX_USE_GPU_RDC\b", txt),
            use_float = occursin(r"#\s*define\s+AMREX_USE_FLOAT\b", txt),
            use_single_precision_particles = occursin(
                r"#\s*define\s+AMREX_SINGLE_PRECISION_PARTICLES\b", txt
            ),
        )
    end
    return (
        use_cuda = false,
        use_omp = true,
        use_mpi = true,
        use_gpu_rdc = false,
        use_float = false,
        use_single_precision_particles = false,
    )
end

function _find_amrex_library(amrex_prefix::String)
    lib_dirs = filter(isdir, [joinpath(amrex_prefix, "lib"), joinpath(amrex_prefix, "lib64")])
    isempty(lib_dirs) && throw(ErrorException("Could not find lib or lib64 under AMReX prefix: $amrex_prefix"))
    sh_ext = Libdl.dlext
    candidates = ("libamrex_3d.$sh_ext", "libamrex.$sh_ext", "libamrex_3d.a", "libamrex.a")
    for ldir in lib_dirs
        for cname in candidates
            fpath = joinpath(ldir, cname)
            if isfile(fpath)
                lname = replace(cname, r"^lib" => "")
                lname = replace(lname, Regex("\\.(" * sh_ext * "|a)\$") => "")
                return (dir = ldir, file = fpath, link_name = lname, is_static = endswith(cname, ".a"))
            end
        end
    end
    return (dir = lib_dirs[1], file = "", link_name = "amrex_3d", is_static = false)
end

function _find_nvcc()
    env_nvcc = strip(get(ENV, "NVCC", ""))
    if !isempty(env_nvcc) && (isfile(env_nvcc) || Sys.which(env_nvcc) !== nothing)
        return env_nvcc
    end
    w = Sys.which("nvcc")
    w !== nothing && return w
    default_nvcc = "/usr/local/cuda/bin/nvcc"
    isfile(default_nvcc) && return default_nvcc
    throw(ErrorException("CUDA-enabled AMReX requires nvcc (set ENV[\"NVCC\"] or add CUDA bin to PATH)."))
end

function _detect_cuda_arch(amrex_prefix::String, amrex_libdir::String)
    env_arch = strip(get(ENV, "AMREX_CUDA_ARCH", ""))
    isempty(env_arch) || return replace(env_arch, "." => "")
    for cmake_path in (
            joinpath(amrex_libdir, "cmake", "AMReX", "AMReXConfig.cmake"),
            joinpath(amrex_prefix, "lib", "cmake", "AMReX", "AMReXConfig.cmake"),
            joinpath(amrex_prefix, "lib64", "cmake", "AMReX", "AMReXConfig.cmake"),
        )
        if isfile(cmake_path)
            m = match(r"AMREX_CUDA_ARCH[^\d]*(\d+)", read(cmake_path, String))
            m !== nothing && return m.captures[1]
        end
    end
    try
        cap = strip(read(`nvidia-smi --query-gpu=compute_cap --format=csv,noheader`, String))
        first_line = first(split(cap, '\n'))
        cleaned = replace(strip(first_line), "." => "")
        all(isdigit, cleaned) && !isempty(cleaned) && return cleaned
    catch
    end
    return "80"
end

function _detect_cuda_fast_math(amrex_prefix::String, amrex_libdir::String)::Bool
    for meta_path in (
            joinpath(amrex_libdir, "pkgconfig", "amrex.pc"),
            joinpath(amrex_prefix, "lib", "pkgconfig", "amrex.pc"),
            joinpath(amrex_prefix, "lib64", "pkgconfig", "amrex.pc"),
            joinpath(amrex_libdir, "cmake", "AMReX", "AMReXConfig.cmake"),
            joinpath(amrex_prefix, "lib", "cmake", "AMReX", "AMReXConfig.cmake"),
            joinpath(amrex_prefix, "lib64", "cmake", "AMReX", "AMReXConfig.cmake"),
        )
        if isfile(meta_path) && occursin(r"-{1,2}use_fast_math\b", read(meta_path, String))
            return true
        end
    end
    return false
end

function _detect_mpi_flags(use_mpi::Bool, is_jll::Bool)
    use_mpi || return (inc_flags = String[], link_flags = String[])
    is_jll && return (inc_flags = String[], link_flags = String["-lmpi"])
    mpicxx = get(ENV, "MPICXX", Sys.which("mpicxx"))
    if mpicxx !== nothing
        for show_flag in ("--showme:compile", "-show")
            try
                out = split(strip(read(`$mpicxx $show_flag`, String)))
                incs = String[s for s in out if startswith(s, "-I") || startswith(s, "-D")]
                if show_flag == "--showme:compile"
                    link_out = split(strip(read(`$mpicxx --showme:link`, String)))
                    links = String[
                        s for s in link_out if startswith(s, "-L") || startswith(s, "-l") || startswith(s, "-Wl,")
                    ]
                    return (inc_flags = incs, link_flags = isempty(links) ? String["-lmpi"] : links)
                else
                    links = String[
                        s for s in out if startswith(s, "-L") || startswith(s, "-l") || startswith(s, "-Wl,")
                    ]
                    return (inc_flags = incs, link_flags = isempty(links) ? String["-lmpi"] : links)
                end
            catch
            end
        end
    end
    return (inc_flags = String[], link_flags = String["-lmpi"])
end

function build_cshim(;
        custom_amrex_prefix::Union{Nothing, String} = nothing,
        out_dir::Union{Nothing, String} = nothing,
        cxx::String = get(ENV, "CXX", "g++")
    )
    if custom_amrex_prefix === nothing && !AMReX_jll.is_available()
        throw(
            ErrorException(
                "AMReX_jll is not available on this platform. " *
                    "Configure a local AMReX installation with AMReX.set_amrex_prefix!(prefix)."
            )
        )
    end
    if Sys.which(cxx) === nothing && !isfile(cxx)
        throw(
            ErrorException(
                "C++ compiler '$cxx' not found. Compiling the AMReX C++ shim requires a C++20 " *
                    "compiler (set via ENV[\"CXX\"], defaulting to \"g++\")."
            )
        )
    end

    cshim_dir = joinpath(@__DIR__, "..", "deps", "cshim")
    core_src = joinpath(cshim_dir, "amrex_jl_core.cu")
    cxxwrap_src = joinpath(cshim_dir, "amrex_jl_cxxwrap.cpp")
    lib_dir = something(out_dir, _shim_scratch_dir(custom_amrex_prefix))
    mkpath(lib_dir)
    out_lib = joinpath(lib_dir, "libamrex_jl_shim." * Libdl.dlext)

    julia_inc = abspath(joinpath(Sys.BINDIR, "..", "include", "julia"))
    julia_lib = abspath(joinpath(Sys.BINDIR, "..", "lib"))

    cxxwrap_prefix = CxxWrap.prefix_path()
    cxxwrap_inc = joinpath(cxxwrap_prefix, "include")
    cxxwrap_lib = joinpath(cxxwrap_prefix, "lib")

    amrex_prefix = something(custom_amrex_prefix, AMReX_jll.artifact_dir)
    amrex_inc = joinpath(amrex_prefix, "include")
    amrex_lib_info = _find_amrex_library(amrex_prefix)
    amrex_lib = amrex_lib_info.dir
    cfg = _detect_amrex_config(amrex_inc)
    mpi_flags = _detect_mpi_flags(cfg.use_mpi, custom_amrex_prefix === nothing)

    inc_flags = String[
        "-I$cshim_dir",
        "-I$julia_inc",
        "-I$cxxwrap_inc",
        "-I$amrex_inc",
    ]
    append!(inc_flags, mpi_flags.inc_flags)

    lib_flags = String[
        "-L$julia_lib",
        "-L$cxxwrap_lib",
        "-L$amrex_lib",
        "-Wl,-rpath,$julia_lib",
        "-Wl,-rpath,$cxxwrap_lib",
        "-Wl,-rpath,$amrex_lib",
    ]

    # Only include AMReX_jll transitive library paths (e.g., MPICH_jll) when building against AMReX_jll.
    if custom_amrex_prefix === nothing
        extra_libs = filter(isdir, AMReX_jll.LIBPATH_list)
        extra_incs = filter(isdir, [joinpath(dirname(p), "include") for p in extra_libs])
        for inc in extra_incs
            push!(inc_flags, "-I$inc")
        end
        for ldir in extra_libs
            push!(lib_flags, "-L$ldir")
            push!(lib_flags, "-Wl,-rpath,$ldir")
        end
    end

    tmp_lib = out_lib * ".tmp.$(getpid())"
    println("Compiling $out_lib ...")
    try
        if !cfg.use_cuda
            cmd_args = String[
                cxx,
                "-shared", "-fPIC", "-O3", "-DNDEBUG", "-std=c++20",
            ]
            cfg.use_omp && push!(cmd_args, "-fopenmp")
            append!(
                cmd_args, String[
                    "-x", "c++", core_src,
                    "-x", "c++", cxxwrap_src,
                    "-o", tmp_lib,
                ]
            )
            append!(cmd_args, inc_flags)
            append!(cmd_args, lib_flags)
            push!(cmd_args, amrex_lib_info.is_static ? amrex_lib_info.file : "-l" * amrex_lib_info.link_name)
            push!(cmd_args, "-lcxxwrap_julia", "-ljulia")
            append!(cmd_args, mpi_flags.link_flags)
            run(Cmd(cmd_args))
        else
            nvcc = _find_nvcc()
            arch = _detect_cuda_arch(amrex_prefix, amrex_lib)
            cuda_root = dirname(dirname(nvcc))
            cuda_inc = joinpath(cuda_root, "include")
            cuda_lib = isdir(joinpath(cuda_root, "lib64")) ? joinpath(cuda_root, "lib64") : joinpath(cuda_root, "lib")
            ccbin = strip(get(ENV, "NVCC_CCBIN", ""))

            pid = getpid()
            core_obj = joinpath(lib_dir, "amrex_jl_core.$(pid).o")
            wrap_obj = joinpath(lib_dir, "amrex_jl_cxxwrap.$(pid).o")
            dlink_obj = joinpath(lib_dir, "amrex_jl_dlink.$(pid).o")
            objs = String[core_obj, wrap_obj]

            nvcc_cmd = String[
                nvcc, "-x", "cu", "--extended-lambda", "--expt-relaxed-constexpr",
                "-Xcudafe", "--diag_suppress=esa_on_defaulted_function_ignored",
                "-std=c++20", "-O3", "-DNDEBUG", "-arch=sm_$arch",
                "-Xcompiler", "-fPIC",
            ]
            cfg.use_gpu_rdc && push!(nvcc_cmd, "--relocatable-device-code=true")
            _detect_cuda_fast_math(amrex_prefix, amrex_lib) &&
                push!(nvcc_cmd, "--use_fast_math")
            if !isempty(ccbin)
                push!(nvcc_cmd, "-ccbin", ccbin)
            end
            cfg.use_omp && push!(nvcc_cmd, "-Xcompiler", "-fopenmp")
            push!(nvcc_cmd, "-I$cshim_dir", "-I$amrex_inc")
            isdir(cuda_inc) && push!(nvcc_cmd, "-I$cuda_inc")
            append!(nvcc_cmd, mpi_flags.inc_flags)
            push!(nvcc_cmd, "-c", core_src, "-o", core_obj)

            cxx_cmd = String[
                cxx, "-std=c++20", "-fPIC", "-O3", "-DNDEBUG",
                "-I$cshim_dir", "-I$julia_inc", "-I$cxxwrap_inc",
                "-c", cxxwrap_src, "-o", wrap_obj,
            ]

            try
                run(Cmd(nvcc_cmd))
                run(Cmd(cxx_cmd))
                need_dlink = cfg.use_gpu_rdc || (amrex_lib_info.is_static && !isempty(amrex_lib_info.file))
                if need_dlink
                    dlink_cmd = String[nvcc, "-arch=sm_$arch", "-dlink", "-Xcompiler", "-fPIC"]
                    !isempty(ccbin) && push!(dlink_cmd, "-ccbin", ccbin)
                    push!(dlink_cmd, "-o", dlink_obj, core_obj)
                    if amrex_lib_info.is_static && !isempty(amrex_lib_info.file)
                        push!(dlink_cmd, amrex_lib_info.file)
                    end
                    run(Cmd(dlink_cmd))
                    push!(objs, dlink_obj)
                end

                link_cmd = String[cxx, "-shared", "-fPIC"]
                cfg.use_omp && push!(link_cmd, "-fopenmp")
                append!(link_cmd, objs)
                push!(link_cmd, "-o", tmp_lib)
                append!(link_cmd, lib_flags)
                if isdir(cuda_lib)
                    push!(link_cmd, "-L$cuda_lib", "-Wl,-rpath,$cuda_lib")
                end
                push!(link_cmd, amrex_lib_info.is_static ? amrex_lib_info.file : "-l" * amrex_lib_info.link_name)
                push!(link_cmd, "-lcxxwrap_julia", "-ljulia", "-lcudart", "-lcurand")
                (dlink_obj in objs) && push!(link_cmd, "-lcudadevrt")
                append!(link_cmd, mpi_flags.link_flags)
                run(Cmd(link_cmd))
            finally
                for f in (core_obj, wrap_obj, dlink_obj)
                    isfile(f) && rm(f; force = true)
                end
            end
        end
        mv(tmp_lib, out_lib; force = true)
    catch
        rm(tmp_lib; force = true)
        rethrow()
    end
    println("Successfully built $out_lib")
    return out_lib
end
