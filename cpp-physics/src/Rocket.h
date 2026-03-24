#pragma once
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
};

class Rocket {
public:
    Rocket() = default;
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

    [[nodiscard]] std::vector<double> get_sensor_data(double target_x, double target_y, std::span<const Asteroid> asteroids) const;
    [[nodiscard]] bool is_alive() const;

private:
    RocketConfig config{};
};