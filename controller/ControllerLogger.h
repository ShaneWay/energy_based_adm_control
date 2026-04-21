#ifndef CONTROLLER_LOGGER_H
#define CONTROLLER_LOGGER_H

#include <vector>
#include <string>
#include <Eigen/Dense>

#include "ControlState.h"
#include "EnergyTank.h"

/**
 * @brief Structure to store a single frame of control data.
 * The orientation is stored as a Rotation Vector (Lie Algebra so(3)).
 */
struct LogData {
    double time;
    Eigen::VectorXd tau;       // Joint command torques [Nm]
    
    // Task space data (e.g. 6D: [x, y, z, rx, ry, rz])
    Eigen::VectorXd x;         // Actual task pose (Translation + Rotation Vector)
    Eigen::VectorXd x_ref;     // Reference task pose
    
    double T, U, E_tank;       // Kinetic, Potential, and Tank energies [J]
    double lambda, gamma, beta;// Energy tank scaling/safety factors

    double P_task;             // Nominal task power [W]
    double P_task_prime;       // Regulated task power [W]
    double P_motion;           // Final robot motion power [W]
};

class ControllerLogger {
public:
    ControllerLogger();

    /**
     * @brief Initialize memory and reserve buffer size.
     * @param expected_steps Number of steps to pre-allocate.
     */
    void init(int expected_steps);

    /**
     * @brief Log a single control step. Orientation is extracted via Lie Algebra log3.
     */
    void logStep(double t, const Eigen::VectorXd& tau, const ControlState& state, const EnergyTank& tank);

    /**
     * @brief Save the current log buffer to a tab-separated TXT file.
     */
    bool saveToTXT(const std::string& filename);

    /**
     * @brief Generate decoupled plots (Position and Orientation separated).
     */
    void plot();

private:
    std::vector<LogData> log_buffer;
};

#endif // CONTROLLER_LOGGER_H