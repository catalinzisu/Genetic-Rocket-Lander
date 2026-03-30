#define _USE_MATH_DEFINES
#include <cmath>

#include "GeneticManager.h"
#include "PhysicsEngine.h"
#include "Rocket.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <omp.h>
#include <span>
#include <string>
#include <vector>

int main() {
    std::cout << std::unitbuf;

    constexpr std::size_t population_size{1600};
    constexpr std::size_t generation_count{450};
    constexpr std::size_t input_count{12};
    constexpr std::size_t hidden_count{16};
    constexpr std::size_t output_count{2};
    constexpr std::size_t weight_count{(input_count * hidden_count) + hidden_count + (hidden_count * output_count) + output_count};
    constexpr double base_mutation_rate{0.25};

    auto physics_engine = std::make_unique<PhysicsEngine>();
    auto genetic_manager = std::make_unique<GeneticManager>(population_size, weight_count);

    struct TrainingScenario {
        double wind_x;
        std::vector<Asteroid> asteroids;
    };

    const std::array<TrainingScenario, 4> training_scenarios{{
        TrainingScenario{0.0, {}},
        TrainingScenario{0.0, {Asteroid{100.0, 300.0, 50.0}, Asteroid{-50.0, 600.0, 70.0}, Asteroid{180.0, 460.0, 48.0}}},
        TrainingScenario{-8.0, {Asteroid{120.0, 350.0, 55.0}, Asteroid{-90.0, 700.0, 60.0}}},
        TrainingScenario{8.0, {Asteroid{60.0, 280.0, 45.0}, Asteroid{-120.0, 640.0, 75.0}}}
    }};
    const std::array<double, 4> scenario_weights{{0.25, 1.5, 1.0, 1.0}};

    const std::span<const Asteroid> replay_asteroids{training_scenarios[1].asteroids};

    std::filesystem::create_directories("data");

    double global_best_fitness{-std::numeric_limits<double>::infinity()};
    std::vector<double> global_best_weights{};
    global_best_weights.reserve(weight_count);

    std::size_t generations_without_improvement{0};

    // Optional: stop long runs when plateau is obvious.
    constexpr std::size_t hard_stagnation_stop{40};

    for (std::size_t generation{0}; generation < generation_count; ++generation) {
        const auto generation_start{std::chrono::steady_clock::now()};
        std::cout << "Starting Generation " << generation + 1 << "..." << '\n';

        std::vector<double> fitness_scores(population_size, -std::numeric_limits<double>::infinity());
        const auto population = genetic_manager->population();

        const std::size_t active_scenario_count =
            (generation < 50) ? 1U :
            (generation < 120) ? 2U :
            training_scenarios.size();

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < static_cast<int>(population.size()); ++i) {
            PhysicsEngine local_engine{};
            double weighted_fitness_sum{0.0};
            double weight_sum{0.0};
            double worst_fitness{std::numeric_limits<double>::infinity()};

            for (std::size_t scenario_index{0}; scenario_index < active_scenario_count; ++scenario_index) {
                const auto& scenario = training_scenarios[scenario_index];
                Rocket rocket{};
                local_engine.set_wind(scenario.wind_x);
                const std::span<const Asteroid> scenario_asteroids{scenario.asteroids};

                // Training loop call: no replay during fitness evaluation
                const double scenario_fitness = local_engine.simulate_full_flight(
                    rocket,
                    population[static_cast<std::size_t>(i)],
                    scenario_asteroids,
                    false);
                weighted_fitness_sum += scenario_fitness * scenario_weights[scenario_index];
                weight_sum += scenario_weights[scenario_index];
                worst_fitness = std::min(worst_fitness, scenario_fitness);
            }

            const double weighted_average =
                (weight_sum > 0.0) ? (weighted_fitness_sum / weight_sum) : -std::numeric_limits<double>::infinity();

            // Robust objective: keep strong average behavior while penalizing catastrophic outcomes.
            fitness_scores[static_cast<std::size_t>(i)] = (0.7 * weighted_average) + (0.3 * worst_fitness);
        }

        double best_fitness{-std::numeric_limits<double>::infinity()};
        bool improved_this_generation{false};

        for (std::size_t i{0}; i < population.size(); ++i) {
            const double fitness{fitness_scores[i]};
            best_fitness = std::max(best_fitness, fitness);

            if (fitness > global_best_fitness) {
                global_best_fitness = fitness;
                global_best_weights = population[i];
                improved_this_generation = true;
            }
        }

        if (improved_this_generation) {
            generations_without_improvement = 0;
        } else {
            ++generations_without_improvement;
        }

        const bool stagnation_detected = (generations_without_improvement >= 10);
        genetic_manager->evolve_generation(fitness_scores, base_mutation_rate, stagnation_detected);

        if (generations_without_improvement >= 20) {
            std::cout << "WARNING: 20 generations without improvement. Keeping top 1%, reseeding 99%." << '\n';
            genetic_manager->reseed_population(0.01); // keep top 1%
            generations_without_improvement = 0;
        }

        if (generations_without_improvement >= hard_stagnation_stop) {
            std::cout << "Stopping early due to stagnation." << '\n';
            break;
        }

        const auto generation_end{std::chrono::steady_clock::now()};
        const std::chrono::duration<double> elapsed{generation_end - generation_start};

        std::cout << "Generation " << generation + 1 << " best fitness: " << best_fitness << '\n';
        std::cout << "Generation " << generation + 1 << " completed in " << elapsed.count() << " s." << '\n';
    }

    Rocket best_rocket{};
    // Final best run: enable replay once
    physics_engine->set_wind(training_scenarios[1].wind_x);
    physics_engine->simulate_full_flight(best_rocket, global_best_weights, replay_asteroids, true);

    const std::span<const std::string> frames{physics_engine->replay_frames()};
    std::ofstream output{"data/best_flight.json", std::ios::out | std::ios::trunc};
    output << "[\n";
    for (std::size_t i{0}; i < frames.size(); ++i) {
        output << frames[i];
        if (i + 1U < frames.size()) {
            output << ",\n";
        }
    }
    output << "\n]";

    std::ofstream weights_output{"data/trained_weights.bin", std::ios::out | std::ios::binary | std::ios::trunc};
    const std::uint64_t weight_count_binary{static_cast<std::uint64_t>(global_best_weights.size())};
    weights_output.write(reinterpret_cast<const char*>(&weight_count_binary), sizeof(weight_count_binary));
    if (!global_best_weights.empty()) {
        weights_output.write(
            reinterpret_cast<const char*>(global_best_weights.data()),
            static_cast<std::streamsize>(global_best_weights.size() * sizeof(double)));
    }

    return 0;
}
