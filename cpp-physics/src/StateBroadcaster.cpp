#include "StateBroadcaster.h"

#include "json.hpp"

/// @brief Converts rocket and asteroid state into a JSON string.
/// @param rocket Rocket state to serialize.
/// @param asteroids Asteroid collection to serialize.
/// @return JSON string with lowercase keys for rocket, lidar, and asteroids.
std::string StateBroadcaster::serialize_state(const Rocket& rocket, std::span<const Asteroid> asteroids) {
    nlohmann::json payload{};

    payload["rocket"] = {
        {"x", rocket.x},
        {"y", rocket.y},
        {"vx", rocket.vx},
        {"vy", rocket.vy},
        {"angle", rocket.angle},
        {"fuel", rocket.fuel},
        {"thrust", rocket.current_thrust_percent},
        {"gimbal", rocket.current_gimbal_angle}
    };

    payload["lidar"] = nlohmann::json::array();
    for (const double distance : rocket.lidar_distances) {
        payload["lidar"].push_back(distance);
    }

    payload["asteroids"] = nlohmann::json::array();
    for (const Asteroid& asteroid : asteroids) {
        payload["asteroids"].push_back({
            {"x", asteroid.x},
            {"y", asteroid.y},
            {"radius", asteroid.radius}
        });
    }

    return payload.dump();
}
