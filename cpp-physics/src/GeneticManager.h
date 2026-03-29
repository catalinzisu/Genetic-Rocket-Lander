#pragma once

#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <vector>

class GeneticManager {
public:
    GeneticManager(std::size_t population_size, std::size_t weight_count);

    [[nodiscard]] std::span<const std::vector<double>> population() const;

    void mutate(std::vector<double>& weights, double mutation_rate, double mutation_strength = 0.1);
    [[nodiscard]] std::vector<double> crossover(const std::vector<double>& p1, const std::vector<double>& p2);

    // Tournament selection (size 5) is used internally.
    void evolve_generation(std::span<const double> fitness_scores, double mutation_rate, bool stagnation_detected);

    // keep_percentage = fraction to keep (e.g. 0.01 keeps top 1%)
    void reseed_population(double keep_percentage);

private:
    [[nodiscard]] std::vector<double> create_random_individual(std::size_t weight_count);

    std::vector<std::vector<double>> population_{};
    std::mt19937 rng_{};

    double best_fitness_seen_{-std::numeric_limits<double>::infinity()};
    std::size_t stagnant_generations_{0};
    std::vector<double> champion_weights_{};

    // Cached from last evolve call so reseed can preserve top K.
    std::vector<double> last_fitness_scores_{};
};
