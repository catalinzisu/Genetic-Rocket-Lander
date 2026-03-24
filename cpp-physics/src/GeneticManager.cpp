#include "GeneticManager.h"

#include <algorithm>
#include <numeric>

/// @brief Creates a genetic manager with randomized initial population.
/// @param population_size Number of individuals to track.
/// @param weight_count Number of weights per individual.
GeneticManager::GeneticManager(const std::size_t population_size, const std::size_t weight_count)
    : population_(population_size, std::vector<double>(weight_count, 0.0)),
      rng_(std::mt19937{std::random_device{}()}) {
    std::uniform_real_distribution<double> init_dist{-1.0, 1.0};
    for (auto& individual : population_) {
        for (double& weight : individual) {
            weight = init_dist(rng_);
        }
    }
}

/// @brief Returns a read-only view of the current population.
/// @return Span of individuals, each represented by a vector of weights.
std::span<const std::vector<double>> GeneticManager::population() const {
    return population_;
}

/// @brief Applies Gaussian mutation to an individual's weights.
/// @param weights Weight vector to mutate.
/// @param mutation_rate Probability per weight to apply mutation.
void GeneticManager::mutate(std::vector<double>& weights, const double mutation_rate) {
    const double clamped_rate{std::clamp(mutation_rate, 0.0, 1.0)};
    std::bernoulli_distribution mutate_pick{clamped_rate};
    std::normal_distribution<double> noise{0.0, 0.1};

    for (double& weight : weights) {
        if (mutate_pick(rng_)) {
            weight += noise(rng_);
        }
    }
}

/// @brief Combines two parent individuals to produce one child.
/// @param p1 First parent weights.
/// @param p2 Second parent weights.
/// @return Child weight vector created via uniform crossover.
std::vector<double> GeneticManager::crossover(const std::vector<double>& p1, const std::vector<double>& p2) {
    const std::size_t child_size{std::max(p1.size(), p2.size())};
    std::vector<double> child(child_size, 0.0);
    std::bernoulli_distribution parent_pick{0.5};

    for (std::size_t i{0}; i < child_size; ++i) {
        const bool use_first_parent{parent_pick(rng_)};
        if (use_first_parent && i < p1.size()) {
            child[i] = p1[i];
        } else if (!use_first_parent && i < p2.size()) {
            child[i] = p2[i];
        } else if (i < p1.size()) {
            child[i] = p1[i];
        } else if (i < p2.size()) {
            child[i] = p2[i];
        }
    }

    return child;
}

/// @brief Produces the next generation from fitness scores.
/// @param fitness_scores Fitness value for each individual in the current population.
/// @param mutation_rate Mutation rate applied to produced children.
void GeneticManager::evolve_generation(std::span<const double> fitness_scores, const double mutation_rate) {
    if (population_.empty() || fitness_scores.size() != population_.size()) {
        return;
    }

    std::vector<std::size_t> ranking(population_.size(), 0U);
    std::iota(ranking.begin(), ranking.end(), 0U);
    std::sort(ranking.begin(), ranking.end(), [&fitness_scores](const std::size_t lhs, const std::size_t rhs) {
        return fitness_scores[lhs] > fitness_scores[rhs];
    });

    std::vector<std::vector<double>> next_generation{};
    next_generation.reserve(population_.size());

    next_generation.push_back(population_[ranking.front()]);

    const std::size_t elite_count{std::min<std::size_t>(5, ranking.size())};
    std::uniform_int_distribution<std::size_t> elite_pick{0, elite_count - 1};

    while (next_generation.size() < population_.size()) {
        const std::vector<double>& parent_a{population_[ranking[elite_pick(rng_)]]};
        const std::vector<double>& parent_b{population_[ranking[elite_pick(rng_)]]};
        std::vector<double> child{crossover(parent_a, parent_b)};
        mutate(child, mutation_rate);
        next_generation.push_back(std::move(child));
    }

    population_ = std::move(next_generation);
}
