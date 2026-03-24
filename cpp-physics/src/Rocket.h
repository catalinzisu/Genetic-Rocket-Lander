#pragma once
#include <array>
#include <vector>
#include <span>
#include <cstdint>

struct Asteroid {
    double x{0.0};
    double y{0.0};
    double radius{0.0};
};

struct RocketConfig {
    static constexpr double dry_mass{25000.0};
    static constexpr double max_fuel{10000.0};
    static constexpr double max_thrust{850000.0};
    static constexpr double fuel_consumption_rate{250.0};
    static constexpr double max_gimbal_angle{0.349};
    static constexpr double max_landing_velocity{-5.0}; // m/s
    static constexpr double max_landing_angle{0.2};    // radians (~11 degrees)
};

class Rocket {
public:
    Rocket() = default;

    /// @brief Resets all rocket state to initial simulation values.
    void reset();

    double x{0.0};
    double y{0.0};
    double vx{0.0};
    double vy{0.0};
    double angle{0.0};
    double angular_velocity{0.0};
    double fuel{0.0};
    double current_thrust_percent{0.0};
    double current_gimbal_angle{0.0};
    bool crashed{false};
    bool landed{false};
    std::array<double, 7> lidar_distances{200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0};

    /// @brief Returns sensor input vector for the navigation model.
    /// @param target_x Target x-position in world space.
    /// @param target_y Target y-position in world space.
    /// @return A vector expected to contain 12 normalized inputs: 5 basic state/target inputs + 7 ray distances.
    /// @note The 7 normalized ray distance inputs are produced by the physics engine and filled outside this class.
    [[nodiscard]] std::vector<double> get_sensor_data(double target_x, double target_y) const;

    /// @brief Indicates whether the rocket is currently in a crashed state.
    /// @return True when crashed due to bounds violation or collision; otherwise false.
    [[nodiscard]] bool is_crashed() const;

private:
    RocketConfig config{};
};