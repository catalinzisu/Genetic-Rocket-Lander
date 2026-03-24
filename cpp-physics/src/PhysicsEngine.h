#pragma once
#include "Rocket.h"
#include <vector>

struct Environment {
    double gravity = 9.81;
    double air_density = 1.225;
    double wind_velocity_x = 0.0;
};

class PhysicsEngine {
public:
    PhysicsEngine();
    void step(Rocket& rocket, double dt, std::span<const Asteroid> asteroids);
    double simulate_full_flight(Rocket& rocket, const std::vector<double>& neural_net_weights);
    void set_wind(double wind_x);

private:
    Environment env;

    struct Derivatives {
        double dx, dy;
        double dvx, dvy;
        double dangle, dangular_velocity;
    };

    Derivatives compute_derivatives(const Rocket& state, double thrust, double gimbal);
    void update_lidar(Rocket& rocket, std::span<const Asteroid> asteroids);
};