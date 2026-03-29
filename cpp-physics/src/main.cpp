#include "GeneticManager.h"
#include "PhysicsEngine.h"
#include "Rocket.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <span>
#include <vector>

/// @brief Runs the evolutionary training loop and prints best fitness each generation.
/// @return Process exit code.
int main() {
    std::cout << std::unitbuf;

    constexpr std::size_t population_size{100};
    constexpr std::size_t generation_count{200};
    constexpr std::size_t input_count{12};
    constexpr std::size_t hidden_count{16};
    constexpr std::size_t output_count{2};
    constexpr std::size_t weight_count{(input_count * hidden_count) + hidden_count + (hidden_count * output_count) + output_count};
    constexpr double mutation_rate{0.08};

    auto physics_engine = std::make_unique<PhysicsEngine>();
    auto genetic_manager = std::make_unique<GeneticManager>(population_size, weight_count);
    const std::vector<Asteroid> training_asteroids{
        Asteroid{100.0, 300.0, 50.0},
        Asteroid{-50.0, 600.0, 70.0}
    };
    const std::span<const Asteroid> asteroid_span{training_asteroids};

    std::filesystem::create_directories("data");

    double global_best_fitness{-std::numeric_limits<double>::infinity()};
    std::vector<double> global_best_weights{};
    global_best_weights.reserve(weight_count);

    for (std::size_t generation{0}; generation < generation_count; ++generation) {
        std::cout << "Starting Generation " << generation + 1 << "..." << '\n';

        std::vector<double> fitness_scores{};
        fitness_scores.reserve(population_size);

        double best_fitness{-std::numeric_limits<double>::infinity()};

        for (const std::vector<double>& weights : genetic_manager->population()) {
            Rocket rocket{};
            const double fitness{physics_engine->simulate_full_flight(rocket, weights, asteroid_span)};
            fitness_scores.push_back(fitness);
            best_fitness = std::max(best_fitness, fitness);

            if (fitness > global_best_fitness) {
                global_best_fitness = fitness;
                global_best_weights = weights;
            }
        }

        std::cout << "Generation " << generation + 1 << " best fitness: " << best_fitness << '\n';
        std::cout << "Generation " << generation + 1 << " completed." << '\n';
        genetic_manager->evolve_generation(fitness_scores, mutation_rate);
    }

    Rocket best_rocket{};
    physics_engine->simulate_full_flight(best_rocket, global_best_weights, asteroid_span);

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
