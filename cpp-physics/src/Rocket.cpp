#include "Rocket.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

/// @brief Resets the rocket state to initial launch conditions.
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
    lidar_distances = {200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0};
}

/// @brief Builds normalized sensor values for navigation and obstacle awareness.
/// @param target_x Target landing/waypoint x-coordinate in world space.
/// @param target_y Target landing/waypoint y-coordinate in world space.
/// @return Sensor vector with 12 normalized values: 5 basic inputs and 7 lidar ray distances.
std::vector<double> Rocket::get_sensor_data(
    double target_x,
    double target_y) const {
    constexpr double distance_norm{1000.0};
    constexpr double velocity_norm{100.0};
    constexpr double angle_norm{std::numbers::pi};
    constexpr double lidar_norm{200.0};

    std::vector<double> sensors{};
    sensors.reserve(12);

    sensors.push_back((target_x - x) / distance_norm);
    sensors.push_back((target_y - y) / distance_norm);
    sensors.push_back(vx / velocity_norm);
    sensors.push_back(vy / velocity_norm);
    sensors.push_back(angle / angle_norm);

    for (const double distance : lidar_distances) {
        sensors.push_back(distance / lidar_norm);
    }

    return sensors;
}

/// @brief Checks whether the rocket remains within valid simulation bounds.
/// @return True when within horizontal limits and above crash depth; otherwise false.
bool Rocket::is_alive() const {
    if (x < -2000.0 || x > 2000.0) {
        return false;
    }

    if (y < -10.0) {
        return false;
    }

    return true;
}
