#
# Atom Slater-Jastrow VMC and FN-DMC
#
# Threaded DMC code; uses OhMyThreads to avoid false sharing
# RNG is built-in default RNG (TaskLocalRNG backed by Xoshiro256++)


using Printf
import Distributions: Normal
using StaticArrays
using Statistics
using Random
using OhMyThreads

import LinearAlgebra: ⋅, dot, norm

# local modules:
push!(LOAD_PATH,".")
using Common
using Utilities
using QMC_Statistics
using SlaterDeterminants
using STOOrbitals
using Jastrow
using VMCstep
using CSF

# for testing purposes only:
#Random.seed!(123456)

possible_args=["atom","order","tau","basis_set","DMCaccuracygoal","Therm","Block","Nw_target","VMConly","VMCaccuracygoal"]
arg_dict = argparse(possible_args)
getval(key,value) = get(arg_dict, key, value)  # shorten calls
# use command line values or defaults
const atom = getval("atom", "")
const order = getval("order", 1)
const Nw_target = getval("Nw_target", 500)
const τ = getval("tau", 0.001)
const DMCaccuracygoal = getval("DMCaccuracygoal", 0.0001)
const basis_set = getval("basis_set", "STO")
const VMConly =  getval("VMConly", false)
const VMCaccuracygoal = getval("VMCaccuracygoal", 0.001)
# thermalization and blocksize in units 1/a.u.
const Therm = getval("Therm", 1.0)
const Block = getval("Block", 0.5)



const κ::Float64 = 10.0  # may need adjustment
const Nwx::Int = VMConly ? Nw_target : 10*Nw_target

# thermalization and blocksize in τ-steps
const Ntherm = floor(Int64,Therm/τ) 
const blocksize = floor(Int64,Block/τ)
println("Therm $Therm 1/a.u. = $Ntherm MC steps")
println("Block $Block 1/a.u. = $blocksize MC steps")


if VMConly    
    @info "VMConly=true: This is a VMC-only calculation"
    @info "VMCaccuracygoal set to $VMCaccuracygoal"
end


atom_data = parse_atom_data(atom)


# Print atom data
println("Atom: ", atom_data.atom)
println("Number of electrons (N): ", atom_data.N)
println("Number of spin-up electrons (Nup): ", atom_data.Nup)
println("Number of spin-down electrons (Ndo): ", atom_data.Ndo)
println("Atomic number (Z): ", atom_data.Z)
println("Exact energy (Eexact): ", atom_data.Eexact)

const N = atom_data.N
const Z = atom_data.Z
const Nup =atom_data.Nup
const Ndo = atom_data.Ndo
const Eexact = atom_data.Eexact

# use default RNG
rng = Random.default_rng()
@show rng

# cutoff to prevent uncontrolled branching near nodal boundaries
# ZSGMA by Zen, Sorella, Gillan, Michaelides and Alfe, PRB 93, 241118 (2016) Eq. (5) and (6)
# factor 0.2 is just a pick 
const Ecut = 0.2*sqrt(N/τ) 

jpara = parse_Jastrow_data(atom, basis_set)

println("Jastrow parameters:")
@show jpara.param


# Select atomic orbital functions
SlaterDeterminants.init(basis_set)
aos = parse_basis_set_data(atom, basis_set)



# Read lc coefficients and nl-combinations from file  
cnls = parse_coeffients_data(atom, basis_set)

# create linear combination of ao's
csfs = read_csf_specs( "atom_data/"*atom*"_"*basis_set)

lc, npara_, nonlin_, lc_ups_, lc_dos_ =
    set_linear_combination_of_orbitals(
        atom_data, aos, csfs
    )


# fix lists of orbitals
const lc_ups = lc_ups_
const lc_dos = lc_dos_


# sanity check
for aos in lc.orbitals
    if length(aos) != N
        @show length(aos),N
        error("lc.orbitals must have length N to accommondate all electrons")
    end
end

# more checks
for (i, det) in enumerate(lc.orbitals)
    println("\nDeterminant $i, coefficient = $(det_coeff(lc, i))")
    for ao in det
        println("  $(ao.orbital_type)  $(ao.spin)")
    end
end
@show lc_ups
@show lc_dos





if VMConly
    const suffix = string(PROGRAM_FILE,"_",atom,"_basis_set=",basis_set)
    const Efile = string("E.vmc.",suffix)
else
    const suffix = string(PROGRAM_FILE,"_",atom,"_order=",order,"_tau=",τ,"_basis_set=",basis_set)
    const Efile = string("E.dmc.",suffix)
end
rm(Efile,force=true)

println("="^40)
@show suffix 
println("Energy output file: ",Efile)
println("="^40)


# collect parameters to one struct
const params = WfParams(lc, jpara)


SlaterDeterminants.init(basis_set)
# 2 for parallel spins, 4 for antiparallel
const s = spinfactor(Nup, Ndo)


# version with default parameters
@inline function φ_T(R ::MMatrix{dim,N,Float64}) 
    return φ_T(R, params)
end


@inline function φ_T(R ::MMatrix{dim,N,Float64}, params ::WfParams)
    return φ_T(R, params.lc, params.jpara)
end

@inline function φ_T(R ::MMatrix{dim,N,Float64}, lc ::LinearCombination, jpara ::JastrowParameters) 
    DD = 0.0    
    for (i,aos) in enumerate(lc.orbitals)        
        ups = aos[lc_ups[i]]
        dos = aos[lc_dos[i]]
        DD += det_coeff(lc, i) * D_up(R, ups) * D_do(R, dos)
    end
    if isapprox(DD,0.0)
        error("φ_T: DD = 0, probably bad orbitals")
    end
    φ_T = φ_T_J(R, jpara, s) * DD
end


@inline function EL(R ::MMatrix{dim,N,Float64}, params::WfParams)
    return EL(R, params.lc, params.jpara)
end


@inline function EL(R ::MMatrix{dim, N, Float64}, lc ::LinearCombination, jpara ::JastrowParameters)
    
    local ∇DD
    
    VL = 0.0 
    TL = 0.0
    DDsum = 0.0
    for (i,aos) in enumerate(lc.orbitals)        
        ups = aos[lc_ups[i]]
        dos = aos[lc_dos[i]]
        # use concrete types
        ups = Vector{typeof(ups[1])}(ups)
        dos = Vector{typeof(dos[1])}(dos)

        # see comments before F(R)           
        DD_occu = det_coeff(lc, i) * D_up(R, ups) * D_do(R, dos)
        TL += -D* DD_occu*( ∇2_up(R, ups) + ∇2_do(R, dos) )

        # fused broadcasting
        Fu = F_up(R, ups)
        Fd = F_do(R, dos)       
        if i == 1
            ∇DD = @. DD_occu * (Fu + Fd)
        else
            @. ∇DD += DD_occu * (Fu + Fd)
        end

        DDsum +=  DD_occu
    end
    TL /= DDsum
    ∇DD .*= inv(2DDsum)
    # ∇ e^J/e^J = ∇J ; FJ := 2 ∇J
    FJ   = F_J(R, jpara, s)     
    
    α, β1, β2, α12 = jpara.param
    ∇2J  = 0.0
    for k in 1:N
        rk  = norm(R[:,k]) 
        ∇2J += -α*2/rk #  2 is dim-1
        VL += -Z/rk
        for i in k+1:N
            ski = s[k,i]
            rki = norm(R[:,k]-R[:,i]) 
            VL += 1/rki
            if ski==2
                ∇2J += 4* α12/(ski*(1+β1*rki)^3)/rki
            else
                ∇2J += 4* α12/(ski*(1+β2*rki)^3)/rki
            end
        end        
    end
    TL += -D * ( dot(∇DD, FJ) + 0.25 * sum(abs2, FJ) +  ∇2J )
    EL = TL + VL    
    EL, TL, VL      
end


# Total drift  F = 2*∇φ_T/φ_T
# F_up returns 2∇D_up/D_up for a single determinant, same with F_do
# so for a linear combination of two determinants the Slater part is 
# F =  2*∇(D_up(1)D_do(1) + D_up(2)D_do(2))/ (D_up(1)D_do(1) + D_up(2)D_do(2))
# = (2*∇D_up(1)*D_do(1) + 2*∇D_do(1)*D_up(1)+ 2*∇D_up(2)*D_do(2) + 2*∇D_do(2)*D_up(2)) /(D_up(1)D_do(1) + D_up(2)D_do(2))
# = (F_up(1)*D_up(1)*D_do(1) + F_do(1)*D_do(1)*D_up(1)+ F_up(2)*D_up(2)*D_do(2) + F_do(2)*D_do(2)*D_up(2))
#        /(D_up(1)D_do(1) + D_up(2)D_do(2))
# If there's only one determinant, this simplifies to
# (F_up(1)*D_up(1)*D_do(1) + F_do(1)*D_do(1)*D_up(1))/(D_up(1)D_do(1)) = F_up(1) + F_do(1).


@inline function drift!(R ::MMatrix{dim,N,Float64}, F ::MMatrix{dim,N,Float64})
    F .= 0.0
    DDsum = 0.0
    for (i,aos) in enumerate(lc.orbitals)
        ups = aos[lc_ups[i]]
        dos = aos[lc_dos[i]]
        #
        cDD = det_coeff(lc, i) * D_up(R, ups) * D_do(R, dos)
        F .+= cDD * ( F_up(R, ups) + F_do(R, dos) )
        DDsum += cDD
    end
    F ./= DDsum  
    F .+= F_J(R, jpara, s)
    return nothing
end
    

# wrapper for drift testing
function F_wrapper(R ::MMatrix{dim,N,Float64})
    F = @MMatrix zeros(dim,N)
    drift!(R, F)
    return F
end


# Drift near nodal surfaces gets very large, which can be approximately
# corrected as in (UNR) Umrigar, Nightingale, Runge, JChemPhys 99, 2865 (1993).
@inline function UNR_scaling!(F ::MMatrix{dim,N,Float64})
    for i = 1:N
        vsq = sum(F[:,i].^2)/4   # v = F/2
        sc = (-1.0 + sqrt(1.0 + 2.0*vsq*τ))/(vsq*τ) 
        # vsq may be very small, no need to scale
        # sc -> 1 as τ -> 0
        sc = min(1.0, sc) 
        F[:,i] = sc*F[:,i]
    end
end


# Asymmetric in x'<->x parts
# ln G = -(x'-x-DτF(x))^2/(4Dτ) = -(x'-x)^2/(4Dτ) +(x'-x)F/2 - Dτ F^2/4
# ln G_asym = (x'-x)F - Dτ F^2/4
@inline function lnG(xp ::MMatrix{dim,N,Float64}, x ::MMatrix{dim,N,Float64}, F ::MMatrix{dim,N,Float64})         
    drift!(x, F)
    dot_dF = 0.0
    F2 = 0.0

    @inbounds for i in 1:N
        for j in 1:dim
            fij = F[j,i]
            dot_dF = muladd(xp[j,i]-x[j,i], fij, dot_dF)
            F2 = muladd(fij, fij, F2)
        end
    end
    return 0.5*dot_dF - 0.25*D*τ*F2
end



@inline function diffusion_drift_step!(x ::MMatrix{dim,N,Float64},
                                       F ::MMatrix{dim,N,Float64},
                                       y ::MMatrix{dim,N,Float64},
                                       z ::MMatrix{dim,N,Float64},
                                       η ::MMatrix{dim,N,Float64})
    #
    # help arrays y and z
    #
    if order==1
        # diffusion(τ)+drift(τ)
        randn!(η)
        drift!(x, F)
        UNR_scaling!(F)
        @. x += sqrt(2*D*τ)*η + D*τ*F 
        
    elseif order==2
        # dangerous! diffusion may have taken a walker near nodal surface
        # UNR scaling can't save if F = ***/0.0  
        
        # diffusion(τ/2)+drift(τ)+diffusion(τ/2)
        #
        # step 1)
        randn!(η)
        @. y = x + sqrt(D*τ)*η
        drift!(y, F)
        UNR_scaling!(F)
        # step 2)
        @. z = y + D*τ/2*F
        drift!(z, F)
        UNR_scaling!(F)
        # step 3)
        randn!(η)
        @. x = y + D*τ*F + sqrt(D*τ)*η       
    end
end



# threaded 
function thermalize!(walker::Vector{Walker}, nsteps::Int, vmc_params::VMC_Params,
                    wfpar = params; ntasks = Threads.nthreads(), adjust = true)
    Nw = length(walker)
    
    @assert Nw > 0
    @assert nsteps > 0

    ntasks = min(ntasks, Nw)

    Ψ = R -> φ_T(R, wfpar)

    # number of sweeps between step-length adjustments.
    adj_period = 5
    # Thermalize walkers in parallel
    for istart in 1:adj_period:nsteps
        nsweeps = min(adj_period, nsteps - istart + 1)
        # fixed step in parallel region
        step = vmc_params.step
        ntry, nacc = tmapreduce((a, b) -> (a[1] + b[1], a[2] + b[2]), # reduce for tuple
                                walker;
                                ntasks = ntasks,
                                scheduler = :dynamic,
                                init = (0, 0) ) do w            
            rng = Random.default_rng()
            ntry_sweep = 0
            nacc_sweep = 0
            for i in 1:nsweeps
                ΨR, ntry_, nacc_ = vmc_step!(w.R, step, Ψ, rng) # threadsafe 
                w.Ψ = ΨR
                ntry_sweep += ntry_
                nacc_sweep += nacc_
            end            
            return ntry_sweep, nacc_sweep
       end
        if adjust
           # adjust step after parallel sweep
           vmc_params.Naccept += nacc
           vmc_params.Ntry += ntry 
           if nsweeps == adj_period
               adjust_step!(vmc_params, ntry , nacc) # short interval acceptance
           end
       end
    end    
    return nothing
end

# Threaded, for DMC only
# Ψmin avoids stuck walkers in DMC (and would ruin VMC)
function generate_walkers!(walker, step; ntasks = Threads.nthreads(), Ψmin = 1.e-3, wfpar = params)
    Nw = length(walker)
    ntasks = min(ntasks, Nw)
    Ψ = R -> φ_T(R, wfpar)

    @tasks for iw in eachindex(walker)
        @set ntasks = ntasks
        @local rng = Random.default_rng()
        
        w = walker[iw]
        while abs(w.Ψ) < Ψmin
            w.Ψ,_,_ = vmc_step!(w.R, step, Ψ, rng)
        end
    end
    Esum = tmapreduce( +, walker; ntasks = ntasks, scheduler = :dynamic, init = 0.0) do w
        E, _, _ = EL(w.R, wfpar)
        w.E = E
        return E
    end   
    E_ave = Esum / Nw
    return E_ave
end

# threaded 
function run_VMC!(walker::Vector{Walker}, vmc_params::VMC_Params,
                 wfpar = params; ntasks = Threads.nthreads() )
       
    Nw = length(walker)

    @assert Nw > 0

    ntasks = min(ntasks, Nw)

    Ψ = R -> φ_T(R, wfpar)
    
    nsteps = 100
    @info "thermalizing $nsteps steps with step adjustment"
    thermalize!(walker, nsteps, vmc_params)
    @info "thermalizing $nsteps steps without step adjustment"
    thermalize!(walker, nsteps, vmc_params; adjust=false)

    println("VMC step = $(vmc_params.step) acceptance = $(vmc_params.Naccept*100.0/vmc_params.Ntry)")
    # parallel VMC
    step = vmc_params.step
    blocksize = 10
    Estat = init_stat(1, blocksize)
    Tstat = init_stat(1, blocksize)
    Vstat = init_stat(1, blocksize)
    TVstat = init_stat(1, blocksize)
    while true
        @tasks for iw in eachindex(walker)
            @set ntasks = ntasks
            @local rng = Random.default_rng()
            walker[iw].Ψ,_,_ = vmc_step!(walker[iw].R, step, Ψ, rng)
        end        
        Esums = tmapreduce( +, walker; ntasks = ntasks, scheduler = :dynamic, init = SVector(0.0,0.0,0.0) ) do w
            E, T, V = EL(w.R, wfpar)
            w.E = E
            return SVector(E,T,V)
        end   
        E_ave = Esums[1] / Nw
        T_ave = Esums[2] / Nw
        V_ave = Esums[3] / Nw
        add_sample!(Estat, E_ave)
        add_sample!(Tstat, T_ave)
        add_sample!(Vstat, V_ave)
        add_sample!(TVstat, -2*T_ave/V_ave)        
        if Estat.finished            
            Eb_ave, Eb_std, E_inputvar2, Nb, Eb_lastblock = get_stats(Estat)
            Tb_ave, Tb_std, _ , _, _ = get_stats(Tstat)
            Vb_ave, Vb_std, _, _, _  = get_stats(Vstat)
            TVb_ave, TVb_std, _, _, _  = get_stats(TVstat)
            @printf("VMC <E> = %.10f ± %.10f  <T> = %.10f ± %.10f  <V> = %.10f ± %.10f  -2<T>/<V> =  %.10f ± %.10f \n",
                    Eb_ave, Eb_std, Tb_ave, Tb_std, Vb_ave, Vb_std, TVb_ave, TVb_std)
            # long VMC only (no DMC)
            if VMConly
                # blocked data to file for post
                open(Efile, "a") do f
                    println(f, Eb_lastblock)
                end
                if (Eb_std<VMCaccuracygoal && Nb>5)
                    println()
                    output_MCresult(Eb_ave, Eb_std)
                    output_MCresult(Tb_ave, Tb_std)
                    output_MCresult(Vb_ave, Vb_std)
                    datafile = string("atom_data/"*atom*"_"*basis_set)
                    @info "appending VMC energy data to atom data file $datafile"
                    open(datafile,"a") do f
                        @printf(f, "# VMC <E> = %.10f ± %.10f  <T> = %.10f ± %.10f  <V> = %.10f ± %.10f  -2<T>/<V> =  %.10f ± %.10f\n",
                                Eb_ave, Eb_std, Tb_ave, Tb_std, Vb_ave, Vb_std, TVb_ave, TVb_std)
                    end
                    println("VMC done. Exiting")
                    exit(0)
                end
            else
                # short VMC before DMC
                if (Eb_std<VMCaccuracygoal && Nb>5) || Nb==20
                    println()
                    output_MCresult(Eb_ave, Eb_std)
                    output_MCresult(Tb_ave, Tb_std)
                    output_MCresult(Vb_ave, Vb_std)
                    println("VMC done, continuing to DMC")
                    return nothing
                end
            end            
        end        
    end
end

function main()
    #
    # -----------------
    # Checks
    
    Nw = 10
    walker =  init_walkers(Nw, Nw, dim, N, φ_T=φ_T, scale=1.0)
    
    
    for i in 1:Nw
        num_check_∇S(walker[i].R, x->φ_T_J(x, jpara, s), x->F_J(x, jpara, s))
    end
    println("Jastrow drift check passed")


    for i in 1:Nw
        num_check_∇S(walker[i].R, φ_T, F_wrapper)
    end
    println("Full drift check passed")

    println("Checking numerically EL against φ_T")

    
    for i in 1:Nw
        R = walker[i].R
        E, _, _ = EL(R, params)
        num_check_EL(R, E, φ_T, x->Common.V(x,N,Z))
    end
    println("Full EL check passed")
    
    println("checks passed")
    # ---------------------

    
    Nw = Nw_target
    walker = init_walkers(Nw, Nwx, dim, N, φ_T=φ_T, scale=1.0)
    #
    # VMC
    #
    vmc_params = VMC_Params(0, 0, 1.)
    run_VMC!(walker[1:Nw], vmc_params)

    
    #
    # DMC
    #
    E_ave = generate_walkers!(walker[1:Nw], vmc_params.step)
    ET = E_ave # trial energy, to be updated
    
    println("ET = $ET")

    alives = Set(1:Nw)

    idmc = -Ntherm
    nE = 1
    
    copies = zeros(Int, Nwx)
    Ntry = 0
    Nacc = 0
   
    
    # init E measurement
    Estat = init_stat(1, blocksize)
    ETstat = init_stat(1, blocksize)
    ELstat = init_stat(1, blocksize)
    
   
    
    while true
        #
        # take a DMC step in each walker
        #
        # counter for clipped E_Ls
        nclipped = 0
        if idmc==0; t0 = time(); end
        
        Ebest = E_ave / nE

        dNtry, dNacc, dnclipped = let ET = ET, walker = walker, Ebest = Ebest, params = params
            @tasks for iw in collect(alives)
                @set reducer = (a, b) -> (a[1] + b[1], a[2] + b[2], a[3] + b[3])
                
                # Allocate task-local scratchpads once per task (zero false sharing)
                @local begin
                    F     = MMatrix{dim, N, Float64}(undef)
                    η     = MMatrix{dim, N, Float64}(undef)
                    Rold  = MMatrix{dim, N, Float64}(undef)
                    help1 = MMatrix{dim, N, Float64}(undef)
                    help2 = MMatrix{dim, N, Float64}(undef)
                end
                
                ELold = walker[iw].E
                Rnew  = walker[iw].R
                Rold .= Rnew
                φTold = walker[iw].Ψ
                
                diffusion_drift_step!(Rnew, F, help1, help2, η)
                
                local_try = 1
                local_acc = 0
                local_clip = 0
                accept = true
                
                # Check if we are still in the positive nodal cell
                φTnew = φ_T(Rnew)
                if !(isfinite(φTnew) && φTnew > 0.0)
                    accept = false
                end
                
                if accept && order == 1
                    # Metropolis-Hastings Detailed Balance
                    Wnew = lnG(Rold, Rnew, F) + 2 * log(φTnew)
                    Wold = lnG(Rnew, Rold, F) + 2 * log(φTold)
                    accept = Wnew > Wold || rand() < exp(Wnew - Wold)
                end
                
                if accept
                    local_acc = 1
                    ELnew, _, _ = EL(Rnew, params)
                    walker[iw].E   = ELnew
                    walker[iw].Ψ   = φTnew
                    walker[iw].age = 0.0
                else
                    ELnew = ELold
                    Rnew .= Rold
                    walker[iw].age += 1.0
                end
                
                Emid = (ELnew + ELold) / 2
                ΔE   = Emid - Ebest
                local_clip = Int(abs(ΔE) > Ecut)
                # Remedy for singular EL near nodal surface
                Sbar   = ET - Ebest - clamp(ΔE, -Ecut, Ecut)
                weight = exp(τ * Sbar)
                copies[iw] = floor(Int64, weight + rand())
                
                # Return this iteration's counter increments to the reducer
                (local_try, local_acc, local_clip)
            end
        end # let
        # Update once after the parallel loop
        Ntry += dNtry
        Nacc += dNacc
        nclipped += dnclipped
       
        # Branching        
        branch!(walker, copies, alives)
        
        # collect energy from walkers
        Nw = length(alives)
        E   = 0.0  
        max_age = 0.0
        @inbounds for iw in alives
            max_age = max(max_age, walker[iw].age)
            Ei = walker[iw].E
            E += Ei
            if idmc > 0
                add_sample!(ELstat, Ei)
            end
        end

        if max_age>50.0
            @warn "A walker age exceeds 50.0, possibly stuck"
            ages = [walker[iw].age for iw in alives]
            @show max_age, count(>(50.0), ages)
        end
        E_ave += E/Nw
        nE += 1
        
        idmc +=1
        
        # update trial energy
        ET = E_ave/nE + κ*log(Nw_target/Nw)
        
        # add new energy data
        if idmc>=0
            add_sample!(Estat, E/Nw)
            add_sample!(ETstat, ET)
        end
        

        if idmc<0
            @printf("DMC therm %10d  τ = %.3e <E> = %.10f E = %.10f ET = %.10f <E>_exact = %.5f  %6d Walkers  acceptance %.3f \
              clipped %d max_age %.2f\n",
                    idmc, τ, E_ave/nE, E/Nw, ET, Eexact, Nw, 100.0*Nacc/Ntry, nclipped, max_age)
        elseif idmc==1
            # estimate block time
            eta = blocksize*(time() - t0)
            if eta>60.0
                eta = round(eta/60.0, digits=1)
                println("Estimated time per block $eta min")
            else
                eta = round(eta, digits=1)
                println("Estimated time per block $eta s")
            end
        end
        
        
        # block data
        # ==========
        # screen and file output
        if Estat.finished            
            Eb_ave, Eb_std, E_inputvar2, Nb, Eb_lastblock = get_stats(Estat)
            ETb_ave, ETb_std, E_inputvar2, _, ET_lastblock = get_stats(ETstat)
            EL_ave, EL_err, EL_inputvar2, _ , EL_lastblock = get_stats(ELstat)
            σEL = sqrt(EL_inputvar2)

            @printf("DMC Block %d <E> = %.10f +/- %.10f <ET> = %.10f +/- %.10f E = %.10f ET = %.10f <E>_exact = %.5f \
                %6d Walkers \n", Nb, Eb_ave, Eb_std, ETb_ave, ETb_std, E/Nw,  ET, Eexact, Nw)

            open(Efile,"a") do f
                println(f,τ," ",Eb_ave," ",Eb_std," ",ETb_ave," ",ETb_std," ",Eexact," ",Nw," ",idmc*τ," ", σEL,
                        " ",Eb_lastblock," ",ET_lastblock," ",EL_lastblock )
            end
                        
            if Nb>10 && Eb_std < DMCaccuracygoal
                println("reached accuracy goal $DMCaccuracygoal")
                println("result: τ  <E>  error")
                @printf("%g ",τ)
                output_MCresult(Eb_ave, Eb_std)
                break
            end
        end
        
        # 
        if idmc==0            
            println("THERMALIZATION ENDS")
            E_ave = E_ave/nE
            nE = 1
        end
    end
    
end

main()
