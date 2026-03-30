#include "PhysicsEngine.h"

#include "NeuralNetwork.h"
#include "Rocket.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <ranges>

/// @brief Constructs a physics engine with default environment parameters.
PhysicsEngine::PhysicsEngine() = default;

/// @brief Returns serialized replay frames captured in the last simulation run.
/// @return Read-only span of JSON state frames.
std::span<const std::string> PhysicsEngine::replay_frames() const {
    return replay_frames_;
}

/// @brief Computes instantaneous state derivatives from current state and controls.
/// @param state Current rocket state.
/// @param thrust Current thrust command in percent [0, 100].
/// @param gimbal Current gimbal angle command in radians.
/// @return Time derivatives for position, velocity, angle, and angular velocity.
PhysicsEngine::Derivatives PhysicsEngine::compute_derivatives(const Rocket& state, double thrust, double gimbal) {
    const double mass = RocketConfig::dry_mass + state.fuel;
    const double thrust_force = (thrust / 100.0) * RocketConfig::max_thrust;

    // Angle convention: 0 rad means rocket points up (positive Y).
    const double thrust_angle = state.angle + gimbal + (std::numbers::pi / 2.0);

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
    if (!std::isfinite(dt) || dt <= 0.0) {
        rocket.crashed = true;
        return;
    }

    const auto collides_with_any_asteroid = [&rocket, asteroids]() {
        return std::ranges::any_of(asteroids, [&rocket](const Asteroid& asteroid) {
            return std::hypot(rocket.x - asteroid.x, rocket.y - asteroid.y) < asteroid.radius;
        });
    };

    if (collides_with_any_asteroid()) {
        rocket.crashed = true;
        return;
    }

    update_lidar(rocket, asteroids);

    const auto make_intermediate_state = [&rocket](const Derivatives& k, const double scale) {
        Rocket state{rocket};
        state.x += k.dx * scale;
        state.y += k.dy * scale;
        state.vx += k.dvx * scale;
        state.vy += k.dvy * scale;
        state.angle += k.dangle * scale;
        state.angular_velocity += k.dangular_velocity * scale;
        return state;
    };

    const double available_fuel{std::max(0.0, rocket.fuel)};
    const double thrust_percent{available_fuel > 0.0 ? std::clamp(rocket.current_thrust_percent, 0.0, 100.0) : 0.0};
    const double gimbal{std::clamp(rocket.current_gimbal_angle, -RocketConfig::max_gimbal_angle, RocketConfig::max_gimbal_angle)};

    // RK4 stage derivatives for state vector [x, y, vx, vy, angle, angular_velocity].
    const Derivatives k1{compute_derivatives(rocket, thrust_percent, gimbal)};
    const Derivatives k2{compute_derivatives(make_intermediate_state(k1, 0.5 * dt), thrust_percent, gimbal)};
    const Derivatives k3{compute_derivatives(make_intermediate_state(k2, 0.5 * dt), thrust_percent, gimbal)};
    const Derivatives k4{compute_derivatives(make_intermediate_state(k3, dt), thrust_percent, gimbal)};

    const double rk4_scale{dt / 6.0};
    rocket.x += rk4_scale * (k1.dx + 2.0 * k2.dx + 2.0 * k3.dx + k4.dx);
    rocket.y += rk4_scale * (k1.dy + 2.0 * k2.dy + 2.0 * k3.dy + k4.dy);
    rocket.vx += rk4_scale * (k1.dvx + 2.0 * k2.dvx + 2.0 * k3.dvx + k4.dvx);
    rocket.vy += rk4_scale * (k1.dvy + 2.0 * k2.dvy + 2.0 * k3.dvy + k4.dvy);
    rocket.angle += rk4_scale * (k1.dangle + 2.0 * k2.dangle + 2.0 * k3.dangle + k4.dangle);
    rocket.angular_velocity += rk4_scale * (k1.dangular_velocity + 2.0 * k2.dangular_velocity + 2.0 * k3.dangular_velocity + k4.dangular_velocity);

    // Fuel conservation logic:
    // If rocket is above 50m and thrust is 0, explicitly avoid fuel burn.
    const bool is_coasting_high_altitude = (rocket.y > 50.0) && (thrust_percent <= 0.0);
    const double fuel_used = is_coasting_high_altitude
        ? 0.0
        : (thrust_percent / 100.0) * RocketConfig::fuel_consumption_rate * dt;
    rocket.fuel = std::max(0.0, rocket.fuel - fuel_used);

    if (rocket.y <= 0.0) {
        rocket.y = 0.0;
        rocket.landed = true;
    }

    if (rocket.y > 20000.0 || std::abs(rocket.x) > 5000.0) {
        rocket.crashed = true;
    }

    if (collides_with_any_asteroid()) {
        rocket.crashed = true;
    }
}

/// @brief Runs a full-flight simulation episode for evaluation.
/// @param rocket Rocket instance used for simulation.
/// @param weights Neural network weights controlling guidance.
/// @param asteroids Obstacles used for lidar updates during rollout.
/// @return Fitness score computed from survival, target proximity, and remaining fuel.
double PhysicsEngine::simulate_full_flight(
    Rocket& rocket,
    const std::vector<double>& weights,
    std::span<const Asteroid> asteroids,
    const bool record_replay) {
    NeuralNetwork nn{};

    // Denser training rollouts, full-fidelity replay mode.
    const double dt{record_replay ? 0.02 : 0.03};
    // No hard "must land by T seconds" objective; only a large safety step cap to avoid infinite loops.
    const std::size_t max_steps{record_replay ? 15000U : 12000U};

    constexpr double target_x{0.0};
    constexpr double target_y{0.0};

    constexpr double max_y{10500.0};
    constexpr double min_x{-2000.0};
    constexpr double max_x{2000.0};

    rocket.reset();

    if (record_replay) {
        replay_frames_.clear();
        replay_frames_.reserve(max_steps + 1U);
        replay_frames_.push_back(state_broadcaster_.serialize_state(rocket, asteroids));
    }

    const double start_distance{std::hypot(rocket.x, rocket.y)};
    double previous_distance{start_distance};
    double previous_target_dx{target_x - rocket.x};
    double previous_abs_x_error{std::abs(target_x - rocket.x)};
    double min_abs_x_error{previous_abs_x_error};
    double shaping_fitness{0.0};
    bool asteroid_collision{false};
    double time_survived{0.0};
    std::size_t step_counter{0};

    const auto collided_with_asteroid = [&rocket, asteroids]() {
        return std::ranges::any_of(asteroids, [&rocket](const Asteroid& asteroid) {
            return std::hypot(rocket.x - asteroid.x, rocket.y - asteroid.y) < asteroid.radius;
        });
    };

    while (!rocket.landed) {
        ++step_counter;
        if (step_counter > max_steps) {
            rocket.crashed = true;
            break;
        }

        if (rocket.is_crashed()) {
            break;
        }

        const double speed_now{std::hypot(rocket.vx, rocket.vy)};
        if (!std::isfinite(rocket.x) || !std::isfinite(rocket.y) || !std::isfinite(speed_now)) {
            rocket.crashed = true;
            break;
        }

        const auto inputs{rocket.get_sensor_data(target_x, target_y)};
        const auto [thrust, gimbal] = nn.feed_forward(inputs, weights);

        double commanded_thrust_percent = thrust * 100.0;
        double commanded_gimbal_angle = gimbal * RocketConfig::max_gimbal_angle;

        // Hybrid assist near ground: keep NN in control at high altitude, add stabilizing guidance close to landing.
        const double altitude_for_assist{std::max(0.0, rocket.y)};
        const double assist_blend =
            (altitude_for_assist >= 3000.0) ? 0.0 :
            (altitude_for_assist <= 350.0) ? 0.92 :
            (0.92 * (3000.0 - altitude_for_assist) / (3000.0 - 350.0));

        if (assist_blend > 0.0) {
            const double abs_x_error = std::abs(rocket.x - target_x);
            const double desired_vy =
                (abs_x_error > 260.0) ? -6.0 :
                (abs_x_error > 140.0) ? -9.0 :
                (altitude_for_assist > 1200.0) ? -16.0 :
                (altitude_for_assist > 700.0) ? -11.0 :
                (altitude_for_assist > 250.0) ? -7.0 :
                -3.5;

            const double mass = RocketConfig::dry_mass + rocket.fuel;
            const double vertical_tilt_loss = std::max(0.35, std::cos(std::abs(rocket.angle)));
            const double required_vertical_accel = ((desired_vy - rocket.vy) / 1.0) + env.gravity;
            double assisted_thrust_percent = std::clamp(
                (mass * std::max(0.0, required_vertical_accel)) / (RocketConfig::max_thrust * vertical_tilt_loss) * 100.0,
                0.0,
                100.0);

            // Stronger terminal braking close to ground.
            if (altitude_for_assist < 450.0) {
                const double descent_excess = std::max(0.0, (-rocket.vy) - 4.0);
                assisted_thrust_percent = std::clamp(
                    assisted_thrust_percent + std::min(35.0, descent_excess * 3.5),
                    0.0,
                    100.0);
            }

            if (altitude_for_assist < 220.0 && rocket.vy < -8.0) {
                assisted_thrust_percent = std::max(assisted_thrust_percent, 95.0);
            }

            const double lateral_gain_x = (altitude_for_assist > 900.0) ? 0.0030 : 0.0016;
            const double lateral_gain_vx = (altitude_for_assist > 900.0) ? 0.075 : 0.06;
            const double desired_angle =
                (altitude_for_assist < 700.0)
                    ? std::clamp((0.0012 * rocket.x) + (0.05 * rocket.vx), -0.16, 0.16)
                    : std::clamp((lateral_gain_x * rocket.x) + (lateral_gain_vx * rocket.vx), -0.26, 0.26);
            const double assisted_gimbal = std::clamp(
                (desired_angle - rocket.angle) * 2.2 - (0.6 * rocket.angular_velocity),
                -RocketConfig::max_gimbal_angle,
                RocketConfig::max_gimbal_angle);

            commanded_thrust_percent =
                ((1.0 - assist_blend) * commanded_thrust_percent) + (assist_blend * assisted_thrust_percent);
            commanded_gimbal_angle =
                ((1.0 - assist_blend) * commanded_gimbal_angle) + (assist_blend * assisted_gimbal);
        }

        rocket.current_thrust_percent = commanded_thrust_percent;
        rocket.current_gimbal_angle = commanded_gimbal_angle;

        step(rocket, dt, asteroids);

        const double current_distance{std::hypot(rocket.x, rocket.y)};
        const double current_abs_x_error{std::abs(target_x - rocket.x)};
        shaping_fitness += (previous_distance - current_distance) * 1.0;
        if (current_abs_x_error < previous_abs_x_error) {
            shaping_fitness += (previous_abs_x_error - current_abs_x_error) * 0.5;
        } else {
            shaping_fitness -= (current_abs_x_error - previous_abs_x_error) * 0.9;
        }
        min_abs_x_error = std::min(min_abs_x_error, current_abs_x_error);

        const double target_dx{target_x - rocket.x};
        if ((target_dx * rocket.vx) < 0.0) {
            shaping_fitness -= 1.2 * std::abs(rocket.vx);
        }

        // Penalize high-speed crossing over target X to reduce overshoot drift.
        if ((previous_target_dx * target_dx) < 0.0 && std::abs(rocket.vx) > 3.0) {
            shaping_fitness -= 8.0 * (std::abs(rocket.vx) - 3.0);
        }

        // Dense descent-profile shaping to encourage earlier braking burns.
        const double altitude{std::max(0.0, rocket.y)};
        const double safe_descent_speed =
            (altitude > 3000.0) ? -35.0 :
            (altitude > 1500.0) ? -24.0 :
            (altitude > 700.0) ? -15.0 :
            (altitude > 250.0) ? -9.0 :
            -4.5;

        if (rocket.vy < safe_descent_speed) {
            shaping_fitness -= (safe_descent_speed - rocket.vy) * 30.0;
        } else if (altitude < 1200.0) {
            shaping_fitness += std::min(6.0, (rocket.vy - safe_descent_speed) * 0.8);
        }

        if (altitude < 2600.0 && current_abs_x_error > 140.0 && rocket.vy < -12.0) {
            shaping_fitness -= 6.0 * (-12.0 - rocket.vy);
        }

        if (altitude < 2200.0 && std::abs(rocket.vx) > 18.0) {
            shaping_fitness -= 7.0 * (std::abs(rocket.vx) - 18.0);
        }

        if (altitude < 800.0) {
            shaping_fitness -= 220.0 * std::abs(rocket.angle);
        }

        if (altitude < 300.0 && rocket.vy < -8.0) {
            shaping_fitness -= 45.0 * (-8.0 - rocket.vy);
        }

        if (altitude < 220.0 && std::abs(rocket.angle) > 0.12) {
            shaping_fitness -= 180.0 * (std::abs(rocket.angle) - 0.12);
        }

        // Strong terminal guidance in low altitude: force lateral error correction before touchdown.
        if (altitude < 1200.0) {
            shaping_fitness -= 0.12 * current_abs_x_error;
            if ((target_dx * rocket.vx) < 0.0) {
                shaping_fitness -= 1.5 * std::abs(rocket.vx);
            }
        }

        if (altitude < 450.0 && std::abs(rocket.vx) > 6.0) {
            shaping_fitness -= 16.0 * (std::abs(rocket.vx) - 6.0);
        }

        if (altitude < 900.0 && std::abs(rocket.vx) > 4.0) {
            shaping_fitness -= 12.0 * (std::abs(rocket.vx) - 4.0);
        }

        shaping_fitness -= 0.006 * std::abs(rocket.x);

        previous_distance = current_distance;
        previous_target_dx = target_dx;
        previous_abs_x_error = current_abs_x_error;

        if (record_replay) {
            replay_frames_.push_back(state_broadcaster_.serialize_state(rocket, asteroids));
        }

        time_survived += dt;

        if (rocket.y > max_y || rocket.x < min_x || rocket.x > max_x) {
            rocket.crashed = true;
            break;
        }

        if (collided_with_asteroid()) {
            rocket.crashed = true;
            asteroid_collision = true;
            break;
        }

        // Training-only early rejection of clearly bad trajectories.
        if (!record_replay) {
            const double current_distance = std::hypot(rocket.x, rocket.y);

            if (time_survived > 8.0 && rocket.y > 10200.0 && rocket.vy >= 0.0) {
                rocket.crashed = true;
                break;
            }

            if (time_survived > 12.0 && current_distance > (start_distance + 1500.0)) {
                rocket.crashed = true;
                break;
            }
        }
    }

    const double final_distance{std::hypot(rocket.x - target_x, rocket.y - target_y)};
    const double final_speed{std::hypot(rocket.vx, rocket.vy)};
    const double final_abs_x_error{std::abs(rocket.x - target_x)};
    const double vertical_impact_speed{std::max(0.0, -rocket.vy)};
    const double horizontal_impact_speed{std::abs(rocket.vx)};
    shaping_fitness = std::clamp(shaping_fitness, -2500.0, 2500.0);
    double fitness = shaping_fitness;
    fitness -= 8.0 * final_distance;
    fitness -= 18.0 * final_abs_x_error;
    fitness -= 16.0 * final_speed;
    fitness -= 230.0 * vertical_impact_speed;
    fitness -= 140.0 * horizontal_impact_speed;
    fitness -= 900.0 * std::abs(rocket.angle);

    const bool is_soft_landing =
        rocket.landed &&
        (std::abs(rocket.x - target_x) < 90.0) &&
        (std::abs(rocket.vx) < 2.0) &&
        (rocket.vy > -5.0) &&
        (std::abs(rocket.angle) < 0.2);

    if (rocket.landed && !is_soft_landing) {
        rocket.crashed = true;
    }

    if (is_soft_landing) {
        fitness += 65000.0;
    } else if (rocket.crashed) {
        fitness -= 9000.0;
        fitness -= 80.0 * final_speed;
        if (vertical_impact_speed > 8.0 && rocket.fuel > 1000.0) {
            fitness -= 0.8 * (rocket.fuel - 1000.0);
        }
        if (asteroid_collision) {
            fitness -= 9000.0;
        }
    } else if (!rocket.landed) {
        const double non_landing_penalty =
            22000.0 +
            (8.0 * final_distance) +
            (90.0 * final_speed) +
            (10.0 * final_abs_x_error);
        fitness -= non_landing_penalty;
        fitness = std::min(fitness, -14000.0 - (4.0 * final_distance));
    }

    return fitness;
}
