#ifndef ENERGY_TANK_H
#define ENERGY_TANK_H

#include "ControlState.h" 
#include "BaseParam.h"    
#include <Eigen/Dense>

class EnergyTank {
public:
    // ================== Energy & Power States ==================
    double E_tank;        // Current energy stored in the tank [J]
    double P_task;        // Nominal power exchanged with the environment (Eq. 12) [W]
    double P_task_prime;  // Regulated power flow into/out of the tank (Eq. 15) [W]
    double P_motion;      // Actual robot motion power (Eq. 23) [W]
    
    // ================== Safety & Scaling Factors ==================
    double k;             // Valve flag for extracting energy from the tank (Eq. 13)
    double j;             // Valve flag for storing energy into the tank (Eq. 13)
    double gamma;         // Power flow scaling factor (Eq. 14)
    
    double lambda_init;   // Initial stiffness scaling factor (Eq. 9)
    double lambda;        // Final stiffness scaling factor (Eq. 16)
    double beta;          // Damping scaling factor for global robot power (Eq. 22)

    // ================== Task Forces (Migrated to paper's formulation) ==================
    Eigen::VectorXd F_k_final; // Scaled Cartesian stiffness force (gamma NOT applied yet) [N]
    Eigen::VectorXd F_b_final; // Cartesian damping force [N]
    
    double T;             // Kinetic energy of the robot [J]
    double U_total;       // Actual potential energy of the springs (Eq. 8) [J]

private:
    double lambda_prev;   // Final stiffness scaling factor from the previous control cycle
    BaseParam params;     // Hardware and limit parameters
    
public:
    EnergyTank();

    void init(const BaseParam& params_in);

    /**
     * @brief Updates the energy tank strictly following the negative signs and formulas 
     * from the IEEE RAL 2025 paper.
     */
    void update(const ControlState& state);
};

#endif // ENERGY_TANK_H