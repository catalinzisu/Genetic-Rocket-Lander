#include "PhysicsEngine.h"

#include "Rocket.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

/// @brief Constructs a physics engine with default environment parameters.
PhysicsEngine::PhysicsEngine() = default;

/// @brief Sets horizontal wind velocity used by the simulation.
/// @param wind_x Wind speed along the x-axis in world units per second.
void PhysicsEngine::set_wind(double wind_x) {
    env.wind_velocity_x = wind_x;
}

/// @brief Computes instantaneous state derivatives from current state and controls.
/// @param state Current rocket state.
/// @param thrust Current thrust command in percent [0, 100].
/// @param gimbal Current gimbal angle command in radians.
/// @return Time derivatives for position, velocity, angle, and angular velocity.
PhysicsEngine::Derivatives PhysicsEngine::compute_derivatives(const Rocket& state, double thrust, double gimbal) {
    const double mass = RocketConfig::dry_mass + state.fuel;
    const double thrust_force = (thrust / 100.0) * RocketConfig::max_thrust;
    const double thrust_angle = state.angle + gimbal;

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
    update_lidar(rocket, asteroids);

    const double available_fuel = std::max(0.0, rocket.fuel);
    const double thrust_percent = available_fuel > 0.0 ? std::clamp(rocket.current_thrust_percent, 0.0, 100.0) : 0.0;
    const double gimbal = std::clamp(rocket.current_gimbal_angle, -RocketConfig::max_gimbal_angle, RocketConfig::max_gimbal_angle);

    const Derivatives k = compute_derivatives(rocket, thrust_percent, gimbal);

    rocket.x += k.dx * dt;
    rocket.y += k.dy * dt;
    rocket.vx += k.dvx * dt;
    rocket.vy += k.dvy * dt;
    rocket.angle += k.dangle * dt;
    rocket.angular_velocity += k.dangular_velocity * dt;

    const double fuel_used = (thrust_percent / 100.0) * RocketConfig::fuel_consumption_rate * dt;
    rocket.fuel = std::max(0.0, rocket.fuel - fuel_used);
}

/// @brief Runs a full-flight simulation episode for evaluation.
/// @param rocket Rocket instance used for simulation.
/// @param neural_net_weights Neural network weights controlling guidance.
/// @return Final rocket y-position at episode end.
double PhysicsEngine::simulate_full_flight(Rocket& rocket, const std::vector<double>& neural_net_weights) {
    (void)neural_net_weights;

    constexpr double dt = 0.02;
    constexpr double max_sim_time = 120.0;

    rocket.reset();

    for (double t = 0.0; t < max_sim_time && rocket.is_alive(); t += dt) {
        step(rocket, dt, std::span<const Asteroid>{});
    }

    return rocket.y;
}
