#include "NeuralNetwork.h"

#include <cmath>
#include <cstddef>

/// @brief Runs a forward pass to compute thrust and gimbal commands.
/// @param inputs Normalized sensor inputs (expected size: 12).
/// @param weights Flat weight/bias buffer.
/// @return Pair of normalized outputs in [0, 1]: {thrust_percent, gimbal_angle}.
std::pair<double, double> NeuralNetwork::feed_forward(
    const std::vector<double>& inputs,
    const std::vector<double>& weights) const {
    constexpr std::size_t input_count{12};
    constexpr std::size_t hidden_count{16};
    constexpr std::size_t output_count{2};

    std::size_t index{0};

    const auto read_weight = [&weights, &index]() {
        if (index < weights.size()) {
            return weights[index++];
        }

        ++index;
        return 0.0;
    };

    const auto get_input = [&inputs](const std::size_t input_index) {
        return input_index < inputs.size() ? inputs[input_index] : 0.0;
    };

    const auto tanh_activation = [](const double value) {
        return std::tanh(value);
    };

    const auto sigmoid_activation = [](const double value) {
        return 1.0 / (1.0 + std::exp(-value));
    };

    double hidden[hidden_count]{};
    for (std::size_t hidden_index{0}; hidden_index < hidden_count; ++hidden_index) {
        double sum{0.0};
        for (std::size_t input_index{0}; input_index < input_count; ++input_index) {
            sum += get_input(input_index) * read_weight();
        }
        sum += read_weight();
        hidden[hidden_index] = tanh_activation(sum);
    }

    double output[output_count]{};
    for (std::size_t output_index{0}; output_index < output_count; ++output_index) {
        double sum{0.0};
        for (std::size_t hidden_index{0}; hidden_index < hidden_count; ++hidden_index) {
            sum += hidden[hidden_index] * read_weight();
        }
        sum += read_weight();
        output[output_index] = sigmoid_activation(sum);
    }

    return {output[0], output[1]};
}
