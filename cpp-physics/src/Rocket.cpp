#include "Rocket.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

/// @brief Resets the rocket state to initial launch conditions.
void Rocket::reset() {
    x = 200.0;
    y = 10000.0; // near-Earth-orbit start altitude
    vx = 0.0;
    vy = 0.0;
    angle = 0.0;
    angular_velocity = 0.0;
    fuel = config.max_fuel;
    current_thrust_percent = 0.0;
    current_gimbal_angle = 0.0;
    crashed = false;
    landed = false;
    lidar_distances = {200.0, 200.0, 200.0, 200.0, 200.0, 200.0 , 200.0};
}

/// @brief Builds normalized sensor values for navigation and obstacle awareness.
/// @param target_x Target landing/waypoint x-coordinate in world space.
/// @param target_y Target landing/waypoint y-coordinate in world space.
/// @return Sensor vector with 12 normalized values: 5 basic inputs and 7 lidar ray distances.
std::array<double, 12> Rocket::get_sensor_data(
    double target_x,
    double target_y) const {
    constexpr double distance_norm{12000.0};
    constexpr double velocity_norm{100.0};
    constexpr double angle_norm{std::numbers::pi};
    constexpr double lidar_norm{200.0};

    const auto clamp_unit = [](const double value) {
        return std::clamp(value, -1.0, 1.0);
    };

    std::array<double, 12> sensors{};
    sensors[0] = clamp_unit((target_x - x) / distance_norm);
    sensors[1] = clamp_unit((target_y - y) / distance_norm);
    sensors[2] = clamp_unit(vx / velocity_norm);
    sensors[3] = clamp_unit(vy / velocity_norm);
    sensors[4] = clamp_unit(angle / angle_norm);

    for (std::size_t i{0}; i < lidar_distances.size(); ++i) {
        sensors[5 + i] = clamp_unit(lidar_distances[i] / lidar_norm);
    }

    return sensors;
}

/// @brief Checks whether the rocket is in a crashed state.
/// @return True when outside horizontal bounds, too far below ground, or collision-crashed.
bool Rocket::is_crashed() const {
    // Single source of truth: PhysicsEngine sets crash state.
    return crashed;
}
