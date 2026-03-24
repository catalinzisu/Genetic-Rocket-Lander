#pragma once

#include "Rocket.h"

#include <span>
#include <string>

/// @brief Serializes simulation state into JSON messages for replay and telemetry.
class StateBroadcaster {
public:
    /// @brief Converts rocket and asteroid state into a JSON string.
    /// @param rocket Rocket state to serialize.
    /// @param asteroids Asteroid collection to serialize.
    /// @return JSON string with lowercase keys for rocket, lidar, and asteroids.
    [[nodiscard]] std::string serialize_state(const Rocket& rocket, std::span<const Asteroid> asteroids);
};
