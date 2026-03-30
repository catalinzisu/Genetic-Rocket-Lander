#pragma once

#include <span>
#include <utility>
#include <vector>

/// @brief Simple feed-forward neural network for rocket control.
/// @details Topology: 12 input neurons -> 16 hidden neurons -> 2 output neurons.
class NeuralNetwork {
public:
    /// @brief Runs a forward pass to compute thrust and gimbal commands.
    /// @param inputs Normalized sensor inputs (expected size: 12).
    /// @param weights Flat weight/bias buffer.
    /// Layout: input->hidden weights (12*16), hidden biases (16), hidden->output weights (16*2), output biases (2).
    /// @return Pair of normalized outputs: thrust in [0, 1] and gimbal command in [-1, 1].
    [[nodiscard]] std::pair<double, double> feed_forward(
        std::span<const double> inputs,
        std::span<const double> weights) const;
};
