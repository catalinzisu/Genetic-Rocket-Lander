#include "Rocket.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <ranges>

void Rocket::reset() {
    x = 0.0;
    y = 0.0;
    vx = 0.0;
    vy = 0.0;
    angle = 0.0;
    angular_velocity = 0.0;
    fuel = config.max_fuel;
    current_thrust_percent = 0.0;
    current_gimbal_angle = 0.0;
}

std::vector<double> Rocket::get_sensor_data(
    double target_x,
    double target_y,
    std::span<const Asteroid> asteroids) const {
    constexpr double distance_norm{1000.0};
    constexpr double velocity_norm{100.0};
    constexpr double angle_norm{3.14159265358979323846};

    std::vector<double> sensors{};
    sensors.reserve(7);

    sensors.push_back((target_x - x) / distance_norm);
    sensors.push_back((target_y - y) / distance_norm);
    sensors.push_back(vx / velocity_norm);
    sensors.push_back(vy / velocity_norm);
    sensors.push_back(angle / angle_norm);

    if (asteroids.empty()) {
        sensors.push_back(1.0);
        sensors.push_back(1.0);
        return sensors;
    }

    const auto closest = std::ranges::min_element(
        asteroids,
        {},
        [this](const Asteroid& asteroid) {
            return std::hypot(asteroid.x - x, asteroid.y - y);
        });

    if (closest == asteroids.end()) {
        sensors.push_back(1.0);
        sensors.push_back(1.0);
        return sensors;
    }

    sensors.push_back((closest->x - x) / distance_norm);
    sensors.push_back((closest->y - y) / distance_norm);

    return sensors;
}

bool Rocket::is_alive() const {
    if (x < -2000.0 || x > 2000.0) {
        return false;
    }

    if (y < -10.0) {
        return false;
    }

    return true;
}
