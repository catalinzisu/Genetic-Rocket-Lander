#include "PhysicsEngine.h"

#include "NeuralNetwork.h"
#include "Rocket.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <ranges>

/// @brief Constructs a physics engine with default environment parameters.
PhysicsEngine::PhysicsEngine() = default;

/// @brief Sets horizontal wind velocity used by the simulation.
/// @param wind_x Wind speed along the x-axis in world units per second.
void PhysicsEngine::set_wind(double wind_x) {
    env.wind_velocity_x = wind_x;
}

/// @brief Returns serialized replay frames captured in the last simulation run.
/// @return Read-only span of JSON state frames.
std::span<const std::string> PhysicsEngine::replay_frames() const {
    return replay_frames_;
}

/// @brief Computes instantaneous state derivatives from current state and controls.
/// @param state Current rocket state.
/// @param thrust Current thrust command in percent [0, 100].
/// @param gimbal Current gimbal angle command in radians.
/// @return Time derivatives for position, velocity, angle, and angular velocity.
PhysicsEngine::Derivatives PhysicsEngine::compute_derivatives(const Rocket& state, double thrust, double gimbal) {
    const double mass = RocketConfig::dry_mass + state.fuel;
    const double thrust_force = (thrust / 100.0) * RocketConfig::max_thrust;

    // Angle convention: 0 rad means rocket points up (positive Y).
    const double thrust_angle = state.angle + gimbal + (M_PI / 2.0);

    const double ax = (thrust_force * std::cos(thrust_angle)) / mass;
    const double ay = (thrust_force * std::sin(thrust_angle)) / mass - env.gravity;

    return Derivatives{
        state.vx,
        state.vy,
        ax,
        ay,
        state.angular_velocity,
        gimbal
    };
}

/// @brief Updates 7 lidar rays by intersecting each ray against asteroid circles.
/// @param rocket Rocket state and output lidar buffer.
/// @param asteroids Obstacles represented as circles in world space.
/// @details For each ray, solves the quadratic equation a*t^2 + b*t + c = 0 with a=1 for normalized directions.
/// The smallest positive t is the hit distance. If no hit is found, max range (200.0) is stored.
void PhysicsEngine::update_lidar(Rocket& rocket, std::span<const Asteroid> asteroids) {
    constexpr std::array<double, 7> ray_offsets{-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6};
    constexpr double max_range = 200.0;

    for (std::size_t i = 0; i < ray_offsets.size(); ++i) {
        const double ray_angle = rocket.angle + ray_offsets[i];
        const double dir_x = std::cos(ray_angle);
        const double dir_y = std::sin(ray_angle);

        double closest_t = std::numeric_limits<double>::infinity();

        for (const Asteroid& asteroid : asteroids) {
            const double oc_x = rocket.x - asteroid.x;
            const double oc_y = rocket.y - asteroid.y;

            const double a = 1.0;
            const double b = 2.0 * (oc_x * dir_x + oc_y * dir_y);
            const double c = (oc_x * oc_x + oc_y * oc_y) - asteroid.radius * asteroid.radius;
            const double discriminant = b * b - 4.0 * a * c;

            if (discriminant < 0.0) {
                continue;
            }

            const double t = (-b - std::sqrt(discriminant)) / (2.0 * a);
            if (t > 0.0) {
                closest_t = std::min(closest_t, t);
            }
        }

        rocket.lidar_distances[i] = std::isfinite(closest_t)
            ? std::min(closest_t, max_range)
            : max_range;
    }
}

/// @brief Advances the simulation by one time step.
/// @param rocket Rocket state to update in place.
/// @param dt Simulation time step in seconds.
/// @param asteroids Obstacles used for lidar updates.
void PhysicsEngine::step(Rocket& rocket, double dt, std::span<const Asteroid> asteroids) {
    if (!std::isfinite(dt) || dt <= 0.0) {
        rocket.crashed = true;
        return;
    }

    const auto collides_with_any_asteroid = [&rocket, asteroids]() {
        return std::ranges::any_of(asteroids, [&rocket](const Asteroid& asteroid) {
            return std::hypot(rocket.x - asteroid.x, rocket.y - asteroid.y) < asteroid.radius;
        });
    };

    if (collides_with_any_asteroid()) {
        rocket.crashed = true;
        return;
    }

    update_lidar(rocket, asteroids);

    const auto make_intermediate_state = [&rocket](const Derivatives& k, const double scale) {
        Rocket state{rocket};
        state.x += k.dx * scale;
        state.y += k.dy * scale;
        state.vx += k.dvx * scale;
        state.vy += k.dvy * scale;
        state.angle += k.dangle * scale;
        state.angular_velocity += k.dangular_velocity * scale;
        return state;
    };

    const double available_fuel{std::max(0.0, rocket.fuel)};
    const double thrust_percent{available_fuel > 0.0 ? std::clamp(rocket.current_thrust_percent, 0.0, 100.0) : 0.0};
    const double gimbal{std::clamp(rocket.current_gimbal_angle, -RocketConfig::max_gimbal_angle, RocketConfig::max_gimbal_angle)};

    // RK4 stage derivatives for state vector [x, y, vx, vy, angle, angular_velocity].
    const Derivatives k1{compute_derivatives(rocket, thrust_percent, gimbal)};
    const Derivatives k2{compute_derivatives(make_intermediate_state(k1, 0.5 * dt), thrust_percent, gimbal)};
    const Derivatives k3{compute_derivatives(make_intermediate_state(k2, 0.5 * dt), thrust_percent, gimbal)};
    const Derivatives k4{compute_derivatives(make_intermediate_state(k3, dt), thrust_percent, gimbal)};

    const double rk4_scale{dt / 6.0};
    rocket.x += rk4_scale * (k1.dx + 2.0 * k2.dx + 2.0 * k3.dx + k4.dx);
    rocket.y += rk4_scale * (k1.dy + 2.0 * k2.dy + 2.0 * k3.dy + k4.dy);
    rocket.vx += rk4_scale * (k1.dvx + 2.0 * k2.dvx + 2.0 * k3.dvx + k4.dvx);
    rocket.vy += rk4_scale * (k1.dvy + 2.0 * k2.dvy + 2.0 * k3.dvy + k4.dvy);
    rocket.angle += rk4_scale * (k1.dangle + 2.0 * k2.dangle + 2.0 * k3.dangle + k4.dangle);
    rocket.angular_velocity += rk4_scale * (k1.dangular_velocity + 2.0 * k2.dangular_velocity + 2.0 * k3.dangular_velocity + k4.dangular_velocity);

    // Fuel conservation logic:
    // If rocket is above 50m and thrust is 0, explicitly avoid fuel burn.
    const bool is_coasting_high_altitude = (rocket.y > 50.0) && (thrust_percent <= 0.0);
    const double fuel_used = is_coasting_high_altitude
        ? 0.0
        : (thrust_percent / 100.0) * RocketConfig::fuel_consumption_rate * dt;
    rocket.fuel = std::max(0.0, rocket.fuel - fuel_used);

    if (rocket.y <= 0.0) {
        rocket.y = 0.0;
        rocket.landed = true;
    }

    if (rocket.y > 5000.0 || std::abs(rocket.x) > 5000.0) {
        rocket.crashed = true;
    }

    if (collides_with_any_asteroid()) {
        rocket.crashed = true;
    }
}

/// @brief Runs a full-flight simulation episode for evaluation.
/// @param rocket Rocket instance used for simulation.
/// @param weights Neural network weights controlling guidance.
/// @param asteroids Obstacles used for lidar updates during rollout.
/// @return Fitness score computed from survival, target proximity, and remaining fuel.
double PhysicsEngine::simulate_full_flight(Rocket& rocket, const std::vector<double>& weights, std::span<const Asteroid> asteroids) {
    NeuralNetwork nn{};

    constexpr double dt{0.02};
    constexpr double max_sim_time{100.0};
    constexpr double target_x{0.0};
    constexpr double target_y{0.0};

    rocket.reset();
    replay_frames_.clear();
    replay_frames_.reserve(static_cast<std::size_t>(max_sim_time / dt) + 1U);
    replay_frames_.push_back(state_broadcaster_.serialize_state(rocket, asteroids));

    const double start_x{rocket.x};
    const double start_y{rocket.y};
    double time_survived{0.0};
    bool fuel_depleted_high_altitude{false};

    // Huge initial negative penalty ("debt").
    double fitness_score{-20000.0};

    const auto distance_to_target = [&rocket, target_x, target_y]() {
        return std::hypot(target_x - rocket.x, target_y - rocket.y);
    };

    const auto crash_distance_score = [&distance_to_target]() {
        const double distance = distance_to_target();
        return 10.0 / (distance + 1.0);
    };

    const auto apply_fuel_penalty = [&fuel_depleted_high_altitude](const double fitness) {
        return fuel_depleted_high_altitude ? fitness * 0.1 : fitness;
    };

    const auto finalize_score = [&apply_fuel_penalty](const double raw_score, const bool is_soft_landing) {
        const double penalized = apply_fuel_penalty(raw_score);
        // Enforce: only successful soft landing can become positive.
        return is_soft_landing ? penalized : std::min(penalized, -1.0);
    };

    const auto collided_with_asteroid = [&rocket, asteroids]() {
        return std::ranges::any_of(asteroids, [&rocket](const Asteroid& asteroid) {
            return std::hypot(rocket.x - asteroid.x, rocket.y - asteroid.y) < asteroid.radius;
        });
    };

    std::size_t step_counter{0};
    while (time_survived < max_sim_time && !rocket.landed) {
        ++step_counter;
        if (step_counter > 10'000U) {
            rocket.crashed = true;
            break;
        }

        if (rocket.is_crashed()) {
            break;
        }

        const double velocity_magnitude{std::hypot(rocket.vx, rocket.vy)};
        if (std::isnan(rocket.y) || std::isnan(velocity_magnitude)) {
            rocket.crashed = true;
            break;
        }

        const std::vector<double> inputs{rocket.get_sensor_data(target_x, target_y)};
        const auto [thrust, gimbal] = nn.feed_forward(inputs, weights);
        rocket.current_thrust_percent = thrust * 100.0;
        rocket.current_gimbal_angle = (gimbal - 0.5) * 2.0 * RocketConfig::max_gimbal_angle;

        step(rocket, dt, asteroids);
        replay_frames_.push_back(state_broadcaster_.serialize_state(rocket, asteroids));
        time_survived += dt;

        if (rocket.fuel <= 0.0 && rocket.y > 20.0) {
            fuel_depleted_high_altitude = true;
        }

        // Debt reduction shaping: survive + move + conserve fuel.
        const double distance_from_start = std::hypot(rocket.x - start_x, rocket.y - start_y);
        fitness_score += 0.8; // survival reward per step
        fitness_score += std::min(distance_from_start * 0.002, 2.0); // movement reward
        fitness_score += (rocket.fuel / RocketConfig::max_fuel) * 0.2; // fuel conservation reward

        if (collided_with_asteroid()) {
            rocket.crashed = true;
            return finalize_score(fitness_score + crash_distance_score(), false);
        }

        if (time_survived >= 5.0 && distance_from_start <= 10.0) {
            rocket.crashed = true;
            return finalize_score(fitness_score + (1.0 / (distance_to_target() + 1.0)), false);
        }

        if (rocket.landed) {
            const bool is_soft_landing =
                (rocket.vy > -5.0) &&
                (std::abs(rocket.vx) < 2.0) &&
                (std::abs(rocket.angle) < 0.2);

            if (is_soft_landing) {
                const double base_distance_score = 1000.0 / (distance_to_target() + 1.0);
                const double fuel_bonus = rocket.fuel * 0.1;
                return finalize_score(fitness_score + base_distance_score + fuel_bonus + 10000.0, true);
            }

            const double speed = std::hypot(rocket.vx, rocket.vy);
            const double speed_reward = 2000.0 / (std::pow(speed, 2.0) + 1.0);
            const double angle_reward = 50.0 / (std::abs(rocket.angle) + 1.0);

            rocket.crashed = true;
            return finalize_score(fitness_score + crash_distance_score() + speed_reward + angle_reward, false);
        }
    }

    if (rocket.is_crashed()) {
        return finalize_score(fitness_score + crash_distance_score(), false);
    }

    const double target_distance = distance_to_target() + 1.0;
    return finalize_score(fitness_score + (1000.0 / target_distance) + (rocket.fuel * 0.05), false);
}
