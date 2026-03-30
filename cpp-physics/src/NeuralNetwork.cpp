#include "NeuralNetwork.h"

#include <array>
#include <cmath>
#include <cstddef>

/// @brief Runs a forward pass to compute thrust and gimbal commands.
/// @param inputs Normalized sensor inputs (expected size: 12).
/// @param weights Flat weight/bias buffer.
/// @return Pair of normalized outputs: thrust in [0, 1] and gimbal command in [-1, 1].
std::pair<double, double> NeuralNetwork::feed_forward(
    std::span<const double> inputs,
    std::span<const double> weights) const {
    constexpr std::size_t input_count{12};
    constexpr std::size_t hidden_count{16};
    constexpr std::size_t output_count{2};
    constexpr std::size_t expected_weight_count{
        (input_count * hidden_count) + hidden_count + (hidden_count * output_count) + output_count};

    if (inputs.size() < input_count || weights.size() < expected_weight_count) {
        return {0.5, 0.0};
    }

    const auto stable_sigmoid = [](const double x) {
        if (x >= 0.0) {
            const double z = std::exp(-x);
            return 1.0 / (1.0 + z);
        }
        const double z = std::exp(x);
        return z / (1.0 + z);
    };

    const double* input_data = inputs.data();
    const double* weight_data = weights.data();

    std::array<double, hidden_count> hidden{};
    constexpr std::size_t input_hidden_weights_count{input_count * hidden_count};
    constexpr std::size_t hidden_bias_offset{input_hidden_weights_count};
    constexpr std::size_t hidden_output_weights_offset{hidden_bias_offset + hidden_count};
    constexpr std::size_t output_bias_offset{hidden_output_weights_offset + (hidden_count * output_count)};

    for (std::size_t hidden_index{0}; hidden_index < hidden_count; ++hidden_index) {
        const std::size_t row_offset{hidden_index * input_count};
        double sum{0.0};

        for (std::size_t input_index{0}; input_index < input_count; ++input_index) {
            sum += input_data[input_index] * weight_data[row_offset + input_index];
        }

        sum += weight_data[hidden_bias_offset + hidden_index];
        hidden[hidden_index] = std::tanh(sum);
    }

    std::array<double, output_count> pre_activation{};
    for (std::size_t output_index{0}; output_index < output_count; ++output_index) {
        const std::size_t row_offset{hidden_output_weights_offset + (output_index * hidden_count)};
        double sum{0.0};

        for (std::size_t hidden_index{0}; hidden_index < hidden_count; ++hidden_index) {
            sum += hidden[hidden_index] * weight_data[row_offset + hidden_index];
        }

        sum += weight_data[output_bias_offset + output_index];
        pre_activation[output_index] = sum;
    }

    const double thrust_output = stable_sigmoid(pre_activation[0]);
    const double gimbal_output = std::tanh(pre_activation[1]);

    return {thrust_output, gimbal_output};
}
