#pragma once

#include <cstddef>
#include <random>
#include <span>
#include <vector>

/// @brief Manages population-based evolution of neural-network weights.
class GeneticManager {
public:
    /// @brief Creates a genetic manager with randomized initial population.
    /// @param population_size Number of individuals to track.
    /// @param weight_count Number of weights per individual.
    GeneticManager(std::size_t population_size, std::size_t weight_count);

    /// @brief Returns a read-only view of the current population.
    /// @return Span of individuals, each represented by a vector of weights.
    [[nodiscard]] std::span<const std::vector<double>> population() const;

    /// @brief Applies Gaussian mutation to an individual's weights.
    /// @param weights Weight vector to mutate.
    /// @param mutation_rate Probability per weight to apply mutation.
    void mutate(std::vector<double>& weights, double mutation_rate);

    /// @brief Combines two parent individuals to produce one child.
    /// @param p1 First parent weights.
    /// @param p2 Second parent weights.
    /// @return Child weight vector created via uniform crossover.
    [[nodiscard]] std::vector<double> crossover(const std::vector<double>& p1, const std::vector<double>& p2);

    /// @brief Produces the next generation from fitness scores.
    /// @param fitness_scores Fitness value for each individual in the current population.
    /// @param mutation_rate Mutation rate applied to produced children.
    void evolve_generation(std::span<const double> fitness_scores, double mutation_rate);

private:
    std::vector<std::vector<double>> population_{};
    std::mt19937 rng_{};
};
