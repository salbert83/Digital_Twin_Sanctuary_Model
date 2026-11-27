using ADTypes
using ForwardDiff
using LinearAlgebra
using LineSearches
using Optim
using OrderedCollections
using Statistics

# Assume the user enters
# x) distance to wall
# y) position on table going left to right
# z) height dart hits wall
function linear_model(samples)
    x = samples[:,1]
    y = samples[:,2]
    z = samples[:,3]
    X = hcat(ones(length(x)), x, y) 
    coeffs = X \ z
    return coeffs
end

function quadratic_model(samples)
    x = samples[:,1]
    y = samples[:,2]
    z = samples[:,3]
    X = hcat(ones(length(z)), x, y, x.^2, x .* y, y.^2)
    coeffs = X \ z
    return coeffs
end

# Suggests a position (x, y) that minimizes the difference between the predicted z value and the target z value
function suggest_position(coeffs, z, x₀, y₀, assembler)
    # Define the function to minimize
    function objective(pos)
        X = assembler(pos)
        pred = sum(X .* coeffs)
        return 0.5 * (pred - z)^2
    end

    # Use optimization to find the angle that minimizes the objective function
    result = Optim.optimize(objective, [x₀, y₀], BFGS(), autodiff = ADTypes.AutoForwardDiff())
    opt_min = Optim.minimizer(result)
    return OrderedDict("suggested distance to wall" => opt_min[1], "suggested position on table" => opt_min[2])
end

# Fit the model to the samples and predict the position that minimizes the difference between the predicted z value and the target z value
function fit_and_predict(model, in_samples, target)
    samples = convert(Matrix{Float64}, in_samples)
    params = MODEL_MAP[model]["fit"](in_samples)
    assembler = ASSEMBLER_MAP[model]
    return suggest_position(params, target, mean(samples[:,1]), mean(samples[:,2]), assembler)
end

# Define a mapping of model names to their corresponding fitting functions
MODEL_MAP = Dict("model1" => Dict("fit" => linear_model)
            , "model2" => Dict("fit" => quadratic_model))

# Define a mapping of model names to their corresponding assembler functions            
ASSEMBLER_MAP = Dict("model1" => (pos) -> [1.0, pos[1], pos[2]]
            , "model2" => (pos) -> [1.0, pos[1], pos[2], pos[1]^2, pos[1]*pos[2], pos[2]^2])

"Models Loaded"