#ifndef CONTROLLER_H
#define CONTROLLER_H

#include "BaseParam.h"
#include "ControlState.h"
#include "EnergyTank.h"
#include <Eigen/Dense>
#include <string>

class Controller {
public:
    explicit Controller(const BaseParam& param_in);

    /**
     * @brief Unified initialization: initializes both kinematics state and energy tank.
     * @param q0 Initial joint angles of the robot (N-DOF).
     */
    void init(const Eigen::VectorXd& q0);

    /**
     * @brief Core control update loop (schedules state updates and tank safety reviews).
     * @param measured_q Current joint angles from sensors.
     * @param measured_dq Current joint velocities from sensors.
     * @return Eigen::VectorXd Joint torque commands to be sent to actuators.
     */
    Eigen::VectorXd update(const Eigen::VectorXd& measured_q, const Eigen::VectorXd& measured_dq);

    /**
     * @brief Set a new target pose for the end-effector.
     * @param target_x Target Cartesian vector (3D position, or 6D position+RPY).
     */
    void setTarget(const Eigen::VectorXd& target_x);

    /**
     * @brief Print the current configuration and real-time state of the system.
     */
    void printSystemStatus() const;

    const EnergyTank& getEnergyTank() const { return energy_tank; }
    const BaseParam& getParams() const { return params; }
    const ControlState& getState() const { return state; }

private:
    BaseParam params;           
    EnergyTank energy_tank; 
    ControlState state; 
};

#endif // CONTROLLER_H