module VMCstep

using StaticArrays
using Random

push!(LOAD_PATH,".")
using Common: VMC_Params
using Utilities: dist1, dist2
export vmc_step!, adjust_step!



# Alternatives

# Non-threaded (VMC_Params would cause race conditions)
function vmc_step!(R::MMatrix{dim, N, Float64}, params ::VMC_Params, Ψ) where {dim,N}
    # sanity checks:
    @assert N <= 1024
    @assert Threads.nthreads()==1 
    if params.step<1e-15
        error("VMC step is zero")
    end
    ΨR = Ψ(R)
    if ΨR < 0.0
        error("Ψ(R)<0, this shouldn't happen.")
    end
    Ψ2 = ΨR^2
    tid = Threads.threadid()
    rrs = reshape(@view(buf[1:(dim*N), tid]), dim, N)
    rand!(rrs)
    d = d_buf[tid]
    @inbounds for i in 1:N
        rr = @view rrs[:, i]
        @. d  = params.step*( rr - 0.5 )
        R[:, i] += d
        Ψ_new = Ψ(R)
        Ψ2_new = Ψ_new^2
        ratio = Ψ2_new/Ψ2
        # Metropolis:
        accept = false        
        params.Ntry +=1
        if Ψ_new<0.0
            # fermi nodal cell change
            accept = false
        else        
            accept = ratio >= 1.0 || ratio > rand() 
        end
        if accept
            params.Naccept +=1
            Ψ2 = Ψ2_new            
        else
            # revert to old value
            R[:, i] -= d
        end        
    end
    sqrt(Ψ2)
end


# Non-threaded, explicit wave function parameters
function vmc_step!(R ::MMatrix{dim,N}, params ::VMC_Params, wf_params ::Vector{Float64}, Ψ) where {dim,N}
    @assert Threads.nthreads()==1
    ΨR(x) = Ψ(x, wf_params)
    Ψ2 = ΨR(R)^2
    rrs = reshape(view(buf, 1:(dim*N)), dim, N)
    rand!(rrs)
    d = @view d_buf[1:dim]
    @inbounds for i in 1:N
        rr = @view rrs[:, i]
        @. d   = params.step*( rr - 0.5 )
        R[:, i] += d
        Ψ2_new = ΨR(R)^2
        ratio = Ψ2_new/Ψ2
        # Metropolis:
        params.Ntry +=1
        accept = ratio >= 1.0 || ratio > rand() 
        if accept
            params.Naccept +=1
            Ψ2 = Ψ2_new            
        else
            # revert to old value
            R[:, i] -= d
        end        
    end
    sqrt(Ψ2)
end


# Threaded (for TaskLocalRNG)
function vmc_step!(R::MMatrix{dim,N,Float64}, step::Float64, Ψ, rng::AbstractRNG = Random.default_rng()) where {dim,N}
    step >= 1e-15 || error("VMC step is zero")
    ΨR = Ψ(R)
    isfinite(ΨR) && ΨR > 0.0 ||
        error("Invalid initial wave function value: $ΨR")
    ntry = 0
    nacc = 0
    @inbounds for i in 1:N
        # save the original particle position
        r_old = SVector{dim,Float64}(ntuple(k -> R[k,i], Val(dim)))  # Val(dim) tells dim is known in compile time
         # propose a displacement.
        for k in 1:dim
            R[k,i] += step * (rand(rng) - 0.5)
        end
        Ψ_new = Ψ(R)
        # stay inside the positive nodal pocket
        ntry += 1
        accept = false
        if isfinite(Ψ_new) && Ψ_new > 0.0
            accept = Ψ_new >= ΨR || rand(rng) < (Ψ_new / ΨR)^2
        end
        if accept
            ΨR = Ψ_new
            nacc += 1
        else
            # restore the original position
            for k in 1:dim
                R[k,i] = r_old[k]
            end
        end
    end
    return ΨR, ntry, nacc
end

#
# Electrons and protons moving, first half electrons, second half protons
# Used in H2 code
# Not to be used with a wave function that has nodes
#
function vmc_step_H2!(R ::MMatrix{dim,N}, params ::Vector{VMC_Params}, Ψ) where {dim,N}
    ΨR = Ψ(R)
    Ψ2 = ΨR^2
    Nhalf = Int(N/2)
    tid = Threads.threadid()
    rrs = reshape(@view(buf[1:(dim*N), tid]), dim, N)
    rand!(rrs)
    d = d_buf[tid]
    # electrons and protons move with different steps
    for i in 1:N
        p = (i <= Nhalf) ? params[1] : params[2]
        rr = @view rrs[:, i]
        @. d  = p.step*( rr - 0.5 )
        R[:, i] += d
        Ψ_new = Ψ(R)
        Ψ2_new = Ψ_new^2
        ratio = Ψ2_new/Ψ2
        # Metropolis:
        p.Ntry +=1
        accept = ratio >= 1.0 || ratio > rand() 

        if accept
            p.Naccept +=1
            Ψ2 = Ψ2_new            
        else
            # revert to old value
            R[:, i] -= d
        end        
    end
    sqrt(Ψ2)
end

#
# Used in H2 code
# Only electrons moving
# Not to be used with a wave function that has nodes

export vmc_step_H2!
    
function vmc_step_H2!(R ::MMatrix{dim, N}, p ::VMC_Params, Ψ) where {dim, N}
    ΨR = Ψ(R)
    Ψ2 = ΨR^2
    Nhalf = Int(N/2)
    tid = Threads.threadid()
    rrs = reshape(view(buf, 1:(dim*N), tid), dim, N)
    rand!(rrs)
    d = d_buf[tid]
    for i in 1:Nhalf
        rr = @view rrs[:, i]
        @. d  = p.step*( rr - 0.5 )
        R[:, i] += d
        Ψ_new = Ψ(R)
        Ψ2_new = Ψ_new^2
        ratio = Ψ2_new/Ψ2
        # Metropolis:
        p.Ntry +=1        
        accept = ratio >= 1.0 || ratio > rand() 

        if accept
            p.Naccept +=1
            Ψ2 = Ψ2_new            
        else
            # revert to old value
            R[:, i] -= d
        end        
    end
    sqrt(Ψ2)
end




const minstep = 1e-5
const maxstep = 20.0

# adjust step to keep acceptance 50-60 %
function adjust_step!(params ::VMC_Params)
    acceptance = params.Naccept*100.0/params.Ntry
    if acceptance<50.0
        params.step *= 0.9
    end
    if acceptance>60.0
        params.step *= 1.1
    end
    params.step = clamp(params.step, minstep, maxstep)
    if params.step == maxstep
        println("BAD Error: step is maxstep ",maxstep)
        @show acceptance
        exit()
    end
end
# same, but use just short interval acceptance
function adjust_step!(params ::VMC_Params, ntry::Int, nacc::Int)
    acceptance = nacc*100.0/ntry
    if acceptance<50.0
        params.step *= 0.9
    end
    if acceptance>60.0
        params.step *= 1.1
    end
    params.step = clamp(params.step, minstep, maxstep)
    if params.step == maxstep
        println("BAD Error: step is maxstep ",maxstep)
        @show acceptance
        exit()
    end
end


end
