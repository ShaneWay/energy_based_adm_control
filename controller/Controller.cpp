#include "Controller.h"
#include <iostream>
#include <iomanip>
#include <pinocchio/algorithm/rnea.hpp>

Controller::Controller(const BaseParam& param_in) 
    : params(param_in) 
{
    // Object instantiation is handled automatically in the initialization list
}

void Controller::init(const Eigen::VectorXd& q0) {
    // 1. Initialize kinematics state and URDF
    state.init(params, q0);
    
    // 2. Initialize energy tank
    energy_tank.init(params);

    // 3. Initialize target pose 
    this->setTarget(params.target_x);
    
    std::cout << "[Controller] Fully Initialized." << std::endl;
    this->printSystemStatus();
}

void Controller::setTarget(const Eigen::VectorXd& target_x) {
    pinocchio::SE3 new_goal = state.pose_ref; // Base on current reference
    if (target_x.size() >= 3) {
        new_goal.translation() = target_x.head<3>();
    }
    if (target_x.size() == 6) {
        double roll_rad  = target_x(3) * (M_PI / 180.0);
        double pitch_rad = target_x(4) * (M_PI / 180.0);
        double yaw_rad   = target_x(5) * (M_PI / 180.0);

        Eigen::AngleAxisd roll(roll_rad, Eigen::Vector3d::UnitX());
        Eigen::AngleAxisd pitch(pitch_rad, Eigen::Vector3d::UnitY());
        Eigen::AngleAxisd yaw(yaw_rad, Eigen::Vector3d::UnitZ());
        new_goal.rotation() = (yaw * pitch * roll).toRotationMatrix();
    }
    state.setTargetGoal(new_goal, params.traj_duration);
}

Eigen::VectorXd Controller::update(const Eigen::VectorXd& measured_q, const Eigen::VectorXd& measured_dq) {

    // 1. Update trajectory interpolator (SLERP for orientation)
    state.updateTrajectory(params.dt);
    
    // 2. Update robot kinematics (SE3 pose, Twist, Jacobian)
    state.update(measured_q, measured_dq, params.task_dof);

    // 3. Energy safety review: update tank, calculate lambda, gamma, beta, F_k, F_b
    energy_tank.update(state);

    // 4. Calculate final safe command torque in Cartesian Space
    // F_task = gamma * F_k + beta * F_b
    Eigen::VectorXd F_task = energy_tank.gamma * energy_tank.F_k_final 
                           + energy_tank.beta * energy_tank.F_b_final;

    // 5. Map Cartesian task forces to Joint Space torques
    Eigen::VectorXd tau_impedance = state.J_T * F_task;

    // 6. Compute Gravity Compensation (Crucial for physical robots)
    Eigen::VectorXd tau_gravity = pinocchio::computeGeneralizedGravity(state.model, *state.data_ptr, state.q);

    // 7. Hardware Safety Lock: Saturate Impedance torque before adding gravity
    double tau_limit = 15.0; // Impedance torque limit [Nm] (Adjust based on safety needs)
    tau_impedance = tau_impedance.cwiseMax(-tau_limit).cwiseMin(tau_limit);
    
    // Final command = Safe Impedance + Gravity
    Eigen::VectorXd tau_cmd = tau_impedance + tau_gravity;

    // ==========================================
    // 8. Real-time logging (Downsampled to 10Hz)
    // ==========================================
    static int print_counter = 0;
    static double total_run_time = 0.0;
    print_counter++;
    total_run_time += params.dt;
    
    if (print_counter >= 100) { 
        std::cout << "\n------------------------------------------------------------\n"
                  << "[Monitor] Real-Time Status\n"
                  << std::fixed << std::setprecision(2) << total_run_time << " s\n"
                  << std::fixed << std::setprecision(3)
                  << "  -> p_ref      : [" << state.pose_ref.translation().transpose() << "]\n"
                  << "  -> p_act      : [" << state.pose.translation().transpose() << "]\n"
                  << "  -> tau_imp    : [" << tau_impedance.transpose() << "]\n"
                  << "  -> tau_cmd    : [" << tau_cmd.transpose() << "]\n"
                  << "  -> E_tank     : " << energy_tank.E_tank << " J\n"
                  << "  -> Safe(L,G,B): (" << energy_tank.lambda << ", " 
                                          << energy_tank.gamma << ", " 
                                          << energy_tank.beta << ")\n"
                  << "------------------------------------------------------------"
                  << std::endl; 
                  
        print_counter = 0; 
    }
    return tau_cmd;
}

// =========================================================
// Print system configuration and running status
// =========================================================
void Controller::printSystemStatus() const {
    std::cout << "\n=======================================================\n";
    std::cout << "                 SYSTEM STATUS REPORT                  \n";
    std::cout << "=======================================================\n";

    // 1. Print BaseParam configuration
    std::cout << "[ BaseParam Configuration ]\n";
    std::cout << "  dt             : " << params.dt << " s\n";
    std::cout << "  run_time       : " << params.run_time << " s\n";
    std::cout << "  urdf_path      : " << params.urdf_path << "\n";
    std::cout << "  target_x       : [" << params.target_x.transpose() << "]\n";
    std::cout << "  traj_duration  : " << params.traj_duration << " s\n";
    
    std::cout << "  E_total_max    : " << params.E_total_max << " J\n";
    std::cout << "  P_motion_max   : " << params.P_motion_max << " W\n";
    std::cout << "  E_tank_limits  : [" << params.E_tank_min << ", " << params.E_tank_max << "] J\n";
    std::cout << "  P_tank_min     : " << params.P_tank_min << " W\n";

    // 2. Print ControlState variables
    std::cout << "\n[ ControlState Variables ]\n";
    std::cout << std::fixed << std::setprecision(4); 
    std::cout << "  q (joints)     : [" << state.q.transpose() << "] rad\n";
    std::cout << "  q_dot          : [" << state.q_dot.transpose() << "] rad/s\n";
    
    // Extract Euler angles for human readability
    Eigen::Vector3d euler_act = state.pose.rotation().eulerAngles(2, 1, 0);
    Eigen::Vector3d euler_ref = state.pose_ref.rotation().eulerAngles(2, 1, 0);

    std::cout << "  pose_act (pos) : [" << state.pose.translation().transpose() << "] m\n";
    std::cout << "  pose_act (rpy) : [" << euler_act(2) << " " << euler_act(1) << " " << euler_act(0) << "] rad\n";
    std::cout << "  pose_ref (pos) : [" << state.pose_ref.translation().transpose() << "] m\n";
    std::cout << "  pose_ref (rpy) : [" << euler_ref(2) << " " << euler_ref(1) << " " << euler_ref(0) << "] rad\n";
    std::cout << "  twist (vel)    : [" << state.twist.transpose() << "]\n";
    
    std::cout << "  Traj tracking  : " << (state.is_tracking ? "Active" : "Done") 
              << " (" << state.traj_time << " / " << state.traj_duration << " s)\n";

    // 3. Print EnergyTank states
    std::cout << "\n[ EnergyTank Safety Limits ]\n";
    std::cout << "  E_tank         : " << energy_tank.E_tank << " J\n";
    std::cout << "  P_task         : " << energy_tank.P_task << " W\n";
    std::cout << "  P_motion       : " << energy_tank.P_motion << " W\n";
    std::cout << "  F_k (Spring F) : [" << energy_tank.F_k_final.transpose() << "] N\n";
    std::cout << "  F_b (Damping F): [" << energy_tank.F_b_final.transpose() << "] N\n";
    std::cout << "  Kinetic (T)    : " << energy_tank.T << " J\n";
    std::cout << "  Potential (U)  : " << energy_tank.U_total << " J\n";
    std::cout << "  lambda (Stiff) : " << energy_tank.lambda << " (Scale F_k)\n";
    std::cout << "  gamma  (Power) : " << energy_tank.gamma << " (Scale F_k)\n";
    std::cout << "  beta   (Damp)  : " << energy_tank.beta << " (Scale F_b)\n";
    std::cout << "=======================================================\n\n";
    
    std::cout.unsetf(std::ios_base::floatfield);
}