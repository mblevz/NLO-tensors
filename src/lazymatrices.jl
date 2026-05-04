# ==========================================
# 1. N-Dimensional Lower Hermitian Wrapper
# ==========================================
struct LowerHermitian{T, N, S<:AbstractArray{T, N}} <: AbstractArray{T, N}
    data::S
    
    # Inner constructor to ensure we have at least 2 dimensions
    function LowerHermitian(data::AbstractArray{T, N}) where {T, N}
        N >= 2 || throw(ArgumentError("Array must have at least 2 dimensions"))
        new{T, N, typeof(data)}(data)
    end
end

Base.size(A::LowerHermitian) = size(A.data)

Base.@propagate_inbounds function Base.getindex(A::LowerHermitian{T, N}, I::Vararg{Int, N}) where {T, N}
    @boundscheck checkbounds(A.data, I...)
    i = I[end-1]
    j = I[end]
    
    if i >= j
        return @inbounds A.data[I...]
    else
        # Extract batch indices and append the swapped last two indices
        batch_idx = I[1:end-2]
        return @inbounds conj(A.data[batch_idx..., j, i])
    end
end

Base.@propagate_inbounds function Base.setindex!(A::LowerHermitian{T, N}, v, I::Vararg{Int, N}) where {T, N}
    @boundscheck checkbounds(A.data, I...)
    i = I[end-1]
    j = I[end]
    
    if i >= j
        @inbounds A.data[I...] = v
    else
        batch_idx = I[1:end-2]
        @inbounds A.data[batch_idx..., j, i] = conj(v)
    end
    return v
end


# ==========================================
# 2. N-Dimensional Lower Antisymmetric Wrapper
# ==========================================
struct LowerAntisymmetric{T, N, S<:AbstractArray{T, N}} <: AbstractArray{T, N}
    data::S
    
    function LowerAntisymmetric(data::AbstractArray{T, N}) where {T, N}
        N >= 2 || throw(ArgumentError("Array must have at least 2 dimensions"))
        new{T, N, typeof(data)}(data)
    end
end

Base.size(A::LowerAntisymmetric) = size(A.data)

Base.@propagate_inbounds function Base.getindex(A::LowerAntisymmetric{T, N}, I::Vararg{Int, N}) where {T, N}
    @boundscheck checkbounds(A.data, I...)
    i = I[end-1]
    j = I[end]
    
    if i >= j
        return @inbounds A.data[I...]
    else
        batch_idx = I[1:end-2]
        return @inbounds -A.data[batch_idx..., j, i]
    end
end

Base.@propagate_inbounds function Base.setindex!(A::LowerAntisymmetric{T, N}, v, I::Vararg{Int, N}) where {T, N}
    @boundscheck checkbounds(A.data, I...)
    i = I[end-1]
    j = I[end]
    
    if i >= j
        @inbounds A.data[I...] = v
    else
        batch_idx = I[1:end-2]
        @inbounds A.data[batch_idx..., j, i] = -v
    end
    return v
end