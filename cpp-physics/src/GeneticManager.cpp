#include "GeneticManager.h"

#include <algorithm>
#include <numeric>

GeneticManager::GeneticManager(const std::size_t population_size, const std::size_t weight_count)
    : population_(population_size, std::vector<double>(weight_count, 0.0)),
      rng_(std::mt19937{std::random_device{}()}) {
    std::uniform_real_distribution<double> init_dist{-1.0, 1.0};
    for (auto& individual : population_) {
        for (double& weight : individual) {
            weight = init_dist(rng_);
        }
    }

    if (!population_.empty()) {
        champion_weights_ = population_.front();
    }
}

std::span<const std::vector<double>> GeneticManager::population() const {
    return population_;
}

void GeneticManager::mutate(std::vector<double>& weights, const double mutation_rate, const double mutation_strength) {
    const double clamped_rate{std::clamp(mutation_rate, 0.0, 1.0)};
    const double clamped_strength{std::max(0.0, mutation_strength)};
    std::bernoulli_distribution mutate_pick{clamped_rate};
    std::normal_distribution<double> noise{0.0, clamped_strength};

    for (double& weight : weights) {
        if (mutate_pick(rng_)) {
            weight += noise(rng_);
        }
    }
}

std::vector<double> GeneticManager::crossover(const std::vector<double>& p1, const std::vector<double>& p2) {
    const std::size_t child_size{std::min(p1.size(), p2.size())};
    std::vector<double> child(child_size, 0.0);
    std::bernoulli_distribution parent_pick{0.5};

    for (std::size_t i{0}; i < child_size; ++i) {
        child[i] = parent_pick(rng_) ? p1[i] : p2[i];
    }

    return child;
}

std::vector<double> GeneticManager::create_random_individual(const std::size_t weight_count) {
    std::vector<double> individual(weight_count, 0.0);
    std::uniform_real_distribution<double> init_dist{-1.0, 1.0};
    for (double& weight : individual) {
        weight = init_dist(rng_);
    }
    return individual;
}

void GeneticManager::evolve_generation(
    std::span<const double> fitness_scores,
    const double mutation_rate,
    const bool stagnation_detected) {
    if (population_.empty() || fitness_scores.size() != population_.size()) {
        return;
    }

    last_fitness_scores_.assign(fitness_scores.begin(), fitness_scores.end());

    const auto best_it = std::max_element(fitness_scores.begin(), fitness_scores.end());
    const std::size_t best_index{static_cast<std::size_t>(std::distance(fitness_scores.begin(), best_it))};
    const double generation_best{*best_it};

    if (generation_best > best_fitness_seen_) {
        best_fitness_seen_ = generation_best;
        stagnant_generations_ = 0;
    } else {
        ++stagnant_generations_;
    }

    champion_weights_ = population_[best_index];

    // Requested: increase mutation to 0.3 during stagnation.
    const double effective_mutation_rate{stagnation_detected ? 0.3 : std::clamp(mutation_rate, 0.0, 1.0)};
    const double effective_mutation_strength{stagnation_detected ? 0.35 : 0.06};

    constexpr std::size_t tournament_size{5};
    std::uniform_int_distribution<std::size_t> pick_any{0, population_.size() - 1};

    const auto tournament_select_index = [&]() {
        std::size_t winner = pick_any(rng_);
        double winner_fitness = fitness_scores[winner];

        for (std::size_t i{1}; i < tournament_size; ++i) {
            const std::size_t candidate = pick_any(rng_);
            if (fitness_scores[candidate] > winner_fitness) {
                winner = candidate;
                winner_fitness = fitness_scores[candidate];
            }
        }

        return winner;
    };

    std::vector<std::vector<double>> next_generation{};
    next_generation.reserve(population_.size());

    // Keep top elites for stability.
    const std::size_t elite_count{std::max<std::size_t>(1, population_.size() / 50)}; // top 2%
    std::vector<std::size_t> ranking(population_.size(), 0U);
    std::iota(ranking.begin(), ranking.end(), 0U);
    std::sort(ranking.begin(), ranking.end(), [&fitness_scores](const std::size_t lhs, const std::size_t rhs) {
        return fitness_scores[lhs] > fitness_scores[rhs];
    });

    for (std::size_t i{0}; i < elite_count && next_generation.size() < population_.size(); ++i) {
        next_generation.push_back(population_[ranking[i]]);
    }

    while (next_generation.size() < population_.size()) {
        const std::size_t parent_a_index{tournament_select_index()};
        const std::size_t parent_b_index{tournament_select_index()};
        std::vector<double> child{crossover(population_[parent_a_index], population_[parent_b_index])};
        mutate(child, effective_mutation_rate, effective_mutation_strength);
        next_generation.push_back(std::move(child));
    }

    population_ = std::move(next_generation);
}

void GeneticManager::reseed_population(const double keep_percentage) {
    if (population_.empty()) {
        return;
    }

    const std::size_t population_size = population_.size();
    const std::size_t weight_count = population_.front().size();
    const double clamped_keep = std::clamp(keep_percentage, 0.0, 1.0);

    // Always keep at least one.
    std::size_t keep_count = static_cast<std::size_t>(static_cast<double>(population_size) * clamped_keep);
    keep_count = std::max<std::size_t>(1, keep_count);

    std::vector<std::size_t> ranking(population_size, 0U);
    std::iota(ranking.begin(), ranking.end(), 0U);

    if (last_fitness_scores_.size() == population_size) {
        std::sort(ranking.begin(), ranking.end(), [this](const std::size_t lhs, const std::size_t rhs) {
            return last_fitness_scores_[lhs] > last_fitness_scores_[rhs];
        });
    } else {
        // Fallback: keep current champion + randoms.
        std::shuffle(ranking.begin(), ranking.end(), rng_);
        ranking[0] = 0;
    }

    std::vector<std::vector<double>> next_generation{};
    next_generation.reserve(population_size);

    for (std::size_t i{0}; i < keep_count; ++i) {
        next_generation.push_back(population_[ranking[i]]);
    }

    champion_weights_ = next_generation.front();

    while (next_generation.size() < population_size) {
        next_generation.push_back(create_random_individual(weight_count));
    }

    population_ = std::move(next_generation);
}
