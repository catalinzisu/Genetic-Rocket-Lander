#pragma once
#include "Rocket.h"
#include "StateBroadcaster.h"

#include <span>
#include <string>
#include <vector>

struct Environment {
    double gravity = 9.81;
    double air_density = 1.225;
    double wind_velocity_x = 0.0;
};

class PhysicsEngine {
public:
    /// @brief Constructs a physics engine with default environment parameters.
    PhysicsEngine();

    /// @brief Advances the simulation by one time step.
    /// @param rocket Rocket state to update in place.
    /// @param dt Simulation time step in seconds.
    /// @param asteroids Obstacles used for lidar updates.
    void step(Rocket& rocket, double dt, std::span<const Asteroid> asteroids);

    /// @brief Runs a full-flight simulation episode and records a replay stream.
    /// @param rocket Rocket instance used for simulation.
    /// @param weights Neural network weights controlling guidance.
    /// @param asteroids Obstacles used for lidar updates during rollout.
    /// @return Fitness score computed from survival, target proximity, and remaining fuel.
    double simulate_full_flight(
        Rocket& rocket,
        const std::vector<double>& weights,
        std::span<const Asteroid> asteroids,
        bool record_replay = false);

    /// @brief Sets horizontal wind velocity used by the simulation.
    /// @param wind_x Wind speed along the x-axis in world units per second.
    void set_wind(double wind_x);

    /// @brief Returns serialized replay frames captured in the last simulation run.
    /// @return Read-only span of JSON state frames.
    [[nodiscard]] std::span<const std::string> replay_frames() const;

private:
    Environment env;

    struct Derivatives {
        double dx, dy;
        double dvx, dvy;
        double dangle, dangular_velocity;
    };

    StateBroadcaster state_broadcaster_{};
    std::vector<std::string> replay_frames_{};

    /// @brief Computes instantaneous state derivatives from current state and controls.
    /// @param state Current rocket state.
    /// @param thrust Current thrust command in percent [0, 100].
    /// @param gimbal Current gimbal angle command in radians.
    /// @return Time derivatives for position, velocity, angle, and angular velocity.
    Derivatives compute_derivatives(const Rocket& state, double thrust, double gimbal);

    /// @brief Updates 7 lidar rays by intersecting each ray against asteroid circles.
    /// @param rocket Rocket state and output lidar buffer.
    /// @param asteroids Obstacles represented as circles in world space.
    void update_lidar(Rocket& rocket, std::span<const Asteroid> asteroids);
};